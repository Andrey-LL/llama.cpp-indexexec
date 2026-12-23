#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

static std::mutex g_tensor_state_clone_callback_mutex;
static ggml_backend_meta_tensor_state_clone_t g_tensor_state_clone_callback = nullptr;
static ggml_backend_meta_tensor_state_release_t g_tensor_state_release_callback = nullptr;
static void * g_tensor_state_clone_callback_userdata = nullptr;

void ggml_backend_meta_set_tensor_state_callbacks(
        ggml_backend_meta_tensor_state_clone_t clone_callback,
        ggml_backend_meta_tensor_state_release_t release_callback, void * userdata) {
    std::lock_guard<std::mutex> lock(g_tensor_state_clone_callback_mutex);
    g_tensor_state_clone_callback = clone_callback;
    g_tensor_state_release_callback = release_callback;
    g_tensor_state_clone_callback_userdata = userdata;
}


const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;

    std::string name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        for (size_t i = 0; i < simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (simple_devs[i]);
            description += ggml_backend_dev_description(simple_devs[i]);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev);

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ false, // Not implemented.
        /* .mmap_support          = */ true,
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                = props->caps.async                && tmp_props.caps.async;
        props->caps.host_buffer          = props->caps.host_buffer          && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr = props->caps.buffer_from_host_ptr && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events               = props->caps.events               && tmp_props.caps.events;
        props->caps.mmap_support         = props->caps.mmap_support         && tmp_props.caps.mmap_support;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
        [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_supports_op(simple_dev, op); });
}

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx      = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_backend_meta_device_context * meta_buft_dev_ctx = (const ggml_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

static size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

static ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    GGML_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

//
// meta backend buffer type
//

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;

    std::string name;

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts) : simple_bufts(std::move(simple_bufts)) {
        name = "Meta(";
        for (size_t i = 0; i < simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

static size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

static ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!ggml_backend_buft_is_host(ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name         = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size   = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .is_host          = */ ggml_backend_meta_buffer_type_is_host,
};

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple ggml backend buffer.
struct ggml_backend_meta_simple_tensor_container {
    std::vector<ggml_context_ptr> ctxs;
    std::map<const ggml_tensor *, std::vector<ggml_tensor *>> simple_tensors;

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(ggml_init(params));
        }
    }
    ggml_backend_meta_simple_tensor_container() {}
};

struct ggml_backend_meta_buffer_context {
    // FIXME
    // Most tensors can simply be stored statically in their own buffer.
    // Externally created views however also need a mapping to simple tensors but they use the buffer of the view source.
    // If external views are simply using that buffer they will slowly deplete its memory.
    // Current solution: rotating set of 2 "compute" containers to hold external views, works correctly for llama.cpp.
    // Long-term: tie the lifetime of external views to the meta backend executing the graph instead,
    //     currently not possible due to graph-external operations in the backend scheduler.
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute[2];
    int stc_compute_index      = 0;
    int stc_compute_index_next = 0;
    std::vector<ggml_backend_buffer_ptr> bufs;
    ggml_backend_meta_tensor_state_clone_t tensor_state_clone_callback = nullptr;
    ggml_backend_meta_tensor_state_release_t tensor_state_release_callback = nullptr;
    void * tensor_state_callback_userdata = nullptr;

    // FIXME
    // The size of the split state cache is unbounded and can theoretically grow infinitely large.
    // However, it is also expensive to build and clearing it on every rebuild in ggml_backend_meta_graph_compute is too expensive.
    static constexpr size_t nbtc = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);
    std::map<std::pair<const ggml_tensor *, bool>, std::pair<ggml_backend_meta_split_state, char[nbtc]>> split_state_cache;

    int debug;

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static,
            ggml_backend_meta_simple_tensor_container & stc_compute_0,
            ggml_backend_meta_simple_tensor_container & stc_compute_1,
            const std::vector<ggml_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)), stc_compute{std::move(stc_compute_0), std::move(stc_compute_1)} {
        this->bufs.reserve(bufs.size());
        for (ggml_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        {
            std::lock_guard<std::mutex> lock(g_tensor_state_clone_callback_mutex);
            tensor_state_clone_callback = g_tensor_state_clone_callback;
            tensor_state_release_callback = g_tensor_state_release_callback;
            tensor_state_callback_userdata = g_tensor_state_clone_callback_userdata;
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
    }

    ggml_backend_meta_simple_tensor_container & get_simple_tensor_container(const ggml_tensor * tensor) {
        if (stc_static.simple_tensors.find(tensor) != stc_static.simple_tensors.end()) {
            return stc_static;
        }
        return stc_compute[stc_compute_index];
    }
};

static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    if (buf_ctx->tensor_state_release_callback != nullptr) {
        auto release_container = [buf_ctx](ggml_backend_meta_simple_tensor_container & stc) {
            for (auto & entry : stc.simple_tensors) {
                for (ggml_tensor * tensor : entry.second) {
                    buf_ctx->tensor_state_release_callback(tensor,
                            buf_ctx->tensor_state_callback_userdata);
                }
            }
            stc.simple_tensors.clear();
        };
        release_container(buf_ctx->stc_static);
        release_container(buf_ctx->stc_compute[0]);
        release_container(buf_ctx->stc_compute[1]);
    }
    delete buf_ctx;
}

static size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_simple_buffer(ggml_backend_buffer_t meta_buf, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    ggml_backend_meta_simple_tensor_container & stc = buf_ctx->get_simple_tensor_container(tensor);
    auto it = stc.simple_tensors.find(tensor);
    if (it == stc.simple_tensors.end()) {
        return nullptr;
    }
    return it->second[index];
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync);

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;

    auto split_states_equal = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto split_state_fully_local = [&](const ggml_backend_meta_split_state & state, const ggml_tensor * source) {
        if (state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return true;
        }
        if (n_bufs != 1 || state.axis < 0 || state.axis >= GGML_MAX_DIMS) {
            return false;
        }
        int64_t local_extent = 0;
        for (size_t segment = 0; segment < state.n_segments; ++segment) {
            local_extent += state.ne[segment * n_bufs] * state.nr[segment];
        }
        return local_extent == source->ne[state.axis];
    };

    auto handle_generic = [&](const std::vector<ggml_backend_meta_split_state> & src_ss, bool scalar_only) -> ggml_backend_meta_split_state {
        if (n_bufs == 1) {
            bool all_sources_fully_local = true;
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                if (!split_state_fully_local(src_ss[i], tensor->src[i])) {
                    all_sources_fully_local = false;
                    break;
                }
            }
            if (all_sources_fully_local) {
                return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            }
        }
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                ret = src_ss[i];
            } else if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            std::fprintf(stderr, "[ggml-meta] cannot propagate split for tensor '%s' op=%s scalar_only=%d ne=%lld,%lld,%lld,%lld\n",
                         tensor->name, ggml_op_name(tensor->op), int(scalar_only),
                         (long long) tensor->ne[0], (long long) tensor->ne[1],
                         (long long) tensor->ne[2], (long long) tensor->ne[3]);
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i]) {
                    std::fprintf(stderr, "[ggml-meta]   src%zu '%s' axis=%d segments=%u ne=%lld,%lld,%lld,%lld\n", i,
                                 tensor->src[i]->name, int(src_ss[i].axis), src_ss[i].n_segments,
                                 (long long) tensor->src[i]->ne[0], (long long) tensor->src[i]->ne[1],
                                 (long long) tensor->src[i]->ne[2], (long long) tensor->src[i]->ne[3]);
                    if (src_ss[i].axis >= 0 && src_ss[i].axis < GGML_MAX_DIMS) {
                        for (size_t s = 0; s < src_ss[i].n_segments; ++s) {
                            std::fprintf(stderr, "[ggml-meta]     segment%zu repeat=%u sizes=", s, src_ss[i].nr[s]);
                            for (size_t j = 0; j < n_bufs; ++j) {
                                std::fprintf(stderr, "%s%lld", j ? "/" : "",
                                    (long long) src_ss[i].ne[s*n_bufs + j]);
                            }
                            std::fprintf(stderr, "\n");
                        }
                    }
                }
            }
        }
        GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        return ret;
    };

    // SSM_SCAN partitions independent heads. Its inputs use different logical
    // axes (state/head, x/head, dt/head, A/head, B/C/group), while its flat
    // output is laid out as repeated per-token y chunks followed by repeated
    // per-sequence state chunks. Preserve that layout as two axis-0 segments.
    auto handle_ssm_scan = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const ggml_tensor * s   = tensor->src[0];
        const ggml_tensor * x   = tensor->src[1];
        const ggml_tensor * ids = tensor->src[6];
        if (!s || !x || !ids || src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_2 ||
                src_ss[1].axis != GGML_BACKEND_SPLIT_AXIS_1 ||
                src_ss[2].axis != GGML_BACKEND_SPLIT_AXIS_0 ||
                src_ss[3].axis != GGML_BACKEND_SPLIT_AXIS_1 ||
                src_ss[4].axis != GGML_BACKEND_SPLIT_AXIS_1 ||
                src_ss[5].axis != GGML_BACKEND_SPLIT_AXIS_1 ||
                src_ss[6].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return handle_generic(src_ss, /*scalar_only =*/ true);
        }

        const int64_t n_heads = x->ne[1];
        const int64_t n_tokens = x->ne[2];
        const int64_t n_seqs = x->ne[3];
        const int64_t K = ggml_get_op_params_i32(tensor, 0);
        if (n_heads <= 0 || n_tokens <= 0 || n_seqs <= 0 || K <= 0 ||
                s->ne[2] != n_heads || s->ne[1] != x->ne[0] ||
                tensor->ne[0] != ggml_nelements(x) + K*s->ne[0]*s->ne[1]*s->ne[2]*ids->ne[0]) {
            return handle_generic(src_ss, /*scalar_only =*/ true);
        }

        auto local_extent = [&](const ggml_backend_meta_split_state & ss, size_t backend) {
            int64_t extent = 0;
            for (size_t segment = 0; segment < ss.n_segments; ++segment) {
                extent += ss.ne[segment*n_bufs + backend] * ss.nr[segment];
            }
            return extent;
        };
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_0, {0}, {0}, 2};
        ret.nr[0] = uint32_t(n_tokens * n_seqs);
        ret.nr[1] = uint32_t(K * ids->ne[0]);
        int64_t assigned_heads = 0;
        for (size_t j = 0; j < n_bufs; ++j) {
            const int64_t local_heads = local_extent(src_ss[1], j);
            if (local_heads < 0 || local_heads > n_heads) {
                return handle_generic(src_ss, /*scalar_only =*/ true);
            }
            for (size_t i = 0; i < 6; ++i) {
                const ggml_tensor * src = tensor->src[i];
                const int64_t full_extent = src->ne[src_ss[i].axis];
                const int64_t part_extent = local_extent(src_ss[i], j);
                if (full_extent <= 0 || part_extent * n_heads != local_heads * full_extent) {
                    return handle_generic(src_ss, /*scalar_only =*/ true);
                }
            }
            ret.ne[j] = x->ne[0] * local_heads;
            ret.ne[n_bufs + j] = s->ne[0] * s->ne[1] * local_heads;
            assigned_heads += local_heads;
        }
        if (assigned_heads != n_heads) {
            return handle_generic(src_ss, /*scalar_only =*/ true);
        }
        const char * trace = std::getenv("GGML_META_SSM_SCAN_OWNER_TRACE");
        if (trace != nullptr && trace[0] != '\0' && trace[0] != '0') {
            std::fprintf(stderr,
                "[ggml-meta] SSM_SCAN head-sharded output segments: y_chunk=%lld state_chunk=%lld y_repeats=%u state_repeats=%u\n",
                (long long) (x->ne[0] * n_heads),
                (long long) (s->ne[0] * s->ne[1] * n_heads), ret.nr[0], ret.nr[1]);
        }
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        // Pointwise multiplication preserves disjoint partial outputs when
        // its other operand is replicated. This is the gate application in
        // an expert-split MoE graph: each backend has only its local expert
        // routes, and multiplying those slots by the same gate must leave
        // them partial until the route slots are reduced.
        if (!assume_sync && tensor->op == GGML_OP_MUL && tensor->src[0] != nullptr &&
                tensor->src[1] != nullptr && tensor->src[2] == nullptr &&
                ggml_are_same_shape(tensor, tensor->src[0]) &&
                ggml_can_repeat(tensor->src[1], tensor)) {
            const ggml_backend_meta_split_state src0_state =
                    ggml_backend_meta_get_split_state(stc, tensor->src[0], /*assume_sync =*/ false);
            const ggml_backend_meta_split_state src1_state =
                    ggml_backend_meta_get_split_state(stc, tensor->src[1], /*assume_sync =*/ false);
            if (src0_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                    src1_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                return src0_state;
            }
        }
        // Prism Hadamard sign vectors are small immutable elementwise factors.
        // Keep them mirrored: different graph sites use them with either a
        // mirrored hidden vector or a feature-sharded one. When the hidden
        // vector is sharded, each backend consumes only its corresponding
        // slice of this replicated vector and the result keeps that shard.
        if (tensor->op == GGML_OP_MUL &&
                std::string(tensor->src[1]->name).rfind("prism.hadamard.signs.", 0) == 0 &&
                src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                tensor->src[1]->ne[0] == tensor->src[0]->ne[src_ss[0].axis]) {
            return src_ss[0];
        }
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        // SSM outputs and their normalization/scale factors can be sharded on
        // axis 1 while the factor remains mirrored. When it spans the same
        // head axis, the local graph can use a view of the matching head range.
        // The factor is broadcast across token/sequence dimensions, so this
        // mapping also applies to multi-token prefill graphs.
        if (tensor->op == GGML_OP_MUL && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                tensor->src[0]->ne[0] == tensor->ne[0] && tensor->src[0]->ne[1] == tensor->ne[1] &&
                tensor->src[0]->ne[2] == tensor->ne[2] && tensor->src[0]->ne[3] == tensor->ne[3] &&
                (tensor->src[1]->ne[0] == 1 || tensor->src[1]->ne[0] == tensor->ne[0]) &&
                tensor->src[1]->ne[1] == tensor->ne[1] &&
                tensor->src[1]->ne[2] == 1 && tensor->src[1]->ne[3] == 1 &&
                ggml_is_contiguous(tensor->src[1])) {
            return src_ss[0];
        }
        // A replicated activation can be added to a feature-sharded vector
        // bias. Keep the output sharded like the bias; the local graph builder
        // below slices the replicated activation to the same feature range.
        if (tensor->op == GGML_OP_ADD &&
                src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                ggml_is_contiguous(tensor->src[0]) &&
                tensor->src[0]->ne[0] == tensor->ne[0] &&
                tensor->src[0]->ne[1] == tensor->ne[1] &&
                tensor->src[0]->ne[2] == 1 && tensor->src[0]->ne[3] == 1 &&
                tensor->src[1]->ne[0] == tensor->ne[0] &&
                tensor->src[1]->ne[1] == 1 && tensor->src[1]->ne[2] == 1 && tensor->src[1]->ne[3] == 1 &&
                tensor->ne[2] == 1 && tensor->ne[3] == 1) {
            return src_ss[1];
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            ggml_backend_meta_split_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            const char * hybrid_split = std::getenv("LLAMA_CPU_GPU_TENSOR_SPLIT");
            if (hybrid_split && hybrid_split[0] != '\0' &&
                    std::strstr(tensor->src[0]->name, ".attn_qkv.weight") != nullptr) {
                return ret;
            }
            ret.nr[0] = 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        // K-sharded MUL_MAT needs a matching activation slice on each backend.
        // The current graph builder only mirrors such activations, so do not
        // advertise a partial-output split that the local matmul cannot run.
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && n_bufs == 1) {
            int64_t local_k = 0;
            for (size_t segment = 0; segment < src_ss[0].n_segments; ++segment) {
                local_k += src_ss[0].ne[segment * n_bufs] * src_ss[0].nr[segment];
            }
            // With one physical backend there is no cross-device reduction.
            // Still require it to own the complete K extent before treating
            // the result as mirrored; a genuinely truncated shard is rejected.
            if (local_k == tensor->src[0]->ne[0]) {
                return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            }
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_mul_mat_id = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const char * expert_split_env = std::getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
        const bool expert_split = expert_split_env != nullptr && std::strcmp(expert_split_env, "1") == 0;
        if (expert_split && tensor->src[0] != nullptr && tensor->src[1] != nullptr && tensor->src[2] != nullptr &&
                src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                tensor->src[0]->ne[3] == 1 && tensor->src[0]->ne[2] > 1) {
            // Each selected expert is owned by exactly one backend. Both
            // backends produce the full [N, top_k, tokens] layout, writing
            // zero for routes owned by the other backend. The existing
            // immediate AllReduce joins disjoint route slots; no K reduction
            // or per-output accumulation order changes.
            ggml_backend_meta_split_state ret = {
                assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL,
                {0}, {1}, 1};
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            for (size_t j = 0; j < n_bufs; ++j) {
                ret.ne[j] = 1;
            }
            }
            return ret;
        }
        return handle_mul_mat(src_ss);
    };

    auto handle_reshape = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    bool used_ssm_scan_view_mapping = false;
    auto handle_view = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (tensor->view_src != nullptr && tensor->view_src->op == GGML_OP_SSM_SCAN &&
                src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[0].n_segments == 2) {
            const ggml_tensor * scan = tensor->view_src;
            const ggml_tensor * x = scan->src[1];
            const ggml_tensor * s = scan->src[0];
            const ggml_tensor * ids = scan->src[6];
            const int64_t K = ggml_get_op_params_i32(scan, 0);
            const size_t y_elements = ggml_nelements(x);
            const size_t state_elements = size_t(s->ne[0]) * size_t(s->ne[1]) *
                    size_t(s->ne[2]) * size_t(ids->ne[0]);
            ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            if (tensor->view_offs == 0 && size_t(ggml_nelements(tensor)) == y_elements &&
                    tensor->ne[0] == x->ne[0] && tensor->ne[1] == x->ne[1] &&
                    tensor->ne[2] == x->ne[2] && tensor->ne[3] == x->ne[3]) {
                // SSM_SCAN assigns complete heads to each backend. In the
                // returned [head_dim, n_head, n_tokens, n_seqs] view, that is
                // an axis-1 split; treating the flat output chunk as axis 0
                // makes the following y + x*D ADD combine different heads.
                ret.axis = GGML_BACKEND_SPLIT_AXIS_1;
                for (size_t j = 0; j < n_bufs; ++j) {
                    GGML_ASSERT(x->ne[0] > 0 && src_ss[0].ne[j] % x->ne[0] == 0);
                    ret.ne[j] = src_ss[0].ne[j] / x->ne[0];
                }
                used_ssm_scan_view_mapping = true;
                return ret;
            }
            if (K == 1 && tensor->view_offs == y_elements * ggml_element_size(scan) &&
                    size_t(ggml_nelements(tensor)) == state_elements) {
                for (size_t j = 0; j < n_bufs; ++j) {
                    ret.ne[j] = src_ss[0].ne[n_bufs + j] * int64_t(src_ss[0].nr[1]);
                }
                used_ssm_scan_view_mapping = true;
                return ret;
            }
        }
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        const int axis = src_ss[0].axis;
        {
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return src_ss[0];
            }
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            GGML_ABORT("fatal error");
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            return src_ss[0];
        }
        GGML_ABORT("view of permuted tensor not implemented");
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (n_bufs == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                split_state_fully_local(src_ss[0], tensor->src[0]) &&
                split_state_fully_local(src_ss[2], tensor->src[2])) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        // A one-buffer Meta backend owns the complete tensor extents. Preserve
        // the ordinary local attention contract instead of requiring split
        // axes for optional per-head sinks when there is no cross-device shard.
        if (n_bufs == 1) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    auto handle_lightning_indexer = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == src_ss[1].axis) {
            const char * hybrid_split = std::getenv("LLAMA_CPU_GPU_TENSOR_SPLIT");
            if (hybrid_split && hybrid_split[0] != '\0' && tensor->src[1] &&
                    std::strstr(tensor->src[1]->name, ".ssm_conv1d.weight") != nullptr) {
                ggml_backend_meta_split_state ret = src_ss[0];
                if (ret.axis == GGML_BACKEND_SPLIT_AXIS_0) ret.axis = GGML_BACKEND_SPLIT_AXIS_1;
                else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_1) ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
                return ret;
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto calculate_split_state = [&]() -> ggml_backend_meta_split_state {
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
            ggml_backend_meta_split_state ret = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        ne_sum += ret.ne[s*n_bufs + j] * ret.nr[s];
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        std::vector<ggml_backend_meta_split_state> src_ss(GGML_MAX_SRC, {GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1});
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                src_ss[i] = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                continue;
            }
            src_ss[i] = ggml_backend_meta_get_split_state(stc, tensor->src[i], /*assume_sync =*/ true);
            GGML_ASSERT(src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }

        ggml_backend_meta_split_state split_state;
        switch (tensor->op) {
            case GGML_OP_NONE: {
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ADD1:
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_ARGMAX:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT: {
                split_state = handle_mul_mat(src_ss);
            } break;
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat_id(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG:
            case GGML_OP_DIAG_MASK_INF:
            case GGML_OP_DIAG_MASK_ZERO: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL:
            case GGML_OP_ARANGE:
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
                split_state = handle_ssm_scan(src_ss);
            break;
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_GLU: {
                if (tensor->src[0] != nullptr && tensor->src[1] != nullptr &&
                        ggml_are_same_shape(tensor->src[0], tensor->src[1]) &&
                        ggml_are_same_shape(tensor, tensor->src[0]) &&
                        src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                        src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
                    split_state = src_ss[1];
                } else if (tensor->src[0] != nullptr && tensor->src[1] != nullptr &&
                        ggml_are_same_shape(tensor->src[0], tensor->src[1]) &&
                        ggml_are_same_shape(tensor, tensor->src[1]) &&
                        src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                        src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
                    split_state = src_ss[0];
                } else {
                    split_state = handle_generic(src_ss, /*scalar_only =*/ false);
                }
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        // SSM_SCAN constructs two output segments that mirror its per-head
        // execution layout; generic single-segment ratio propagation would
        // collapse those chunks into one and break the views of y and state.
        if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS && tensor->op != GGML_OP_SSM_SCAN &&
                !used_ssm_scan_view_mapping) {
            bool first_src_split_by_axis = true;
            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            if (split_state.ne[j] % div != 0) {
                                std::fprintf(stderr, "[ggml-meta] split ratio mismatch: node=%s op=%s axis=%d ne=%lld src%zu=%s src_axis=%d src_ne=%lld part=%lld div=%lld\n",
                                    tensor->name, ggml_op_name(tensor->op), (int) split_state.axis,
                                    (long long) tensor->ne[split_state.axis], i, tensor->src[i]->name,
                                    (int) src_ss[i].axis, (long long) tensor->src[i]->ne[src_ss[i].axis],
                                    (long long) split_state.ne[j], (long long) div);
                            }
                            GGML_ASSERT(split_state.ne[j] % div == 0);
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        const int64_t lhs = split_state.ne[j] * split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis];
                        const int64_t rhs = sum * tensor->ne[split_state.axis];
                        if (lhs != rhs) {
                            std::fprintf(stderr, "[ggml-meta] split ratio shape mismatch: node=%s op=%s axis=%d ne=%lld src%zu=%s src_axis=%d src_ne=%lld lhs=%lld rhs=%lld\n",
                                tensor->name, ggml_op_name(tensor->op), (int) split_state.axis,
                                (long long) tensor->ne[split_state.axis], i, tensor->src[i]->name,
                                (int) src_ss[i].axis, (long long) tensor->src[i]->ne[src_ss[i].axis],
                                (long long) lhs, (long long) rhs);
                        }
                        GGML_ASSERT(lhs == rhs);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
        if (n_bufs == 1 && split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS &&
                split_state.n_segments == 1 && split_state.nr[0] == 1 &&
                split_state.ne[0] == tensor->ne[split_state.axis]) {
            // A split over one physical backend is a complete local tensor,
            // not a distributed shard. Collapsing the axis lets views and
            // permutes pass through the existing single-buffer path.
            split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        return split_state;
    };

    const std::pair key = std::make_pair(tensor, assume_sync);
    auto it = buf_ctx->split_state_cache.find(key);
    if (it != buf_ctx->split_state_cache.end() && memcmp(it->second.second, (const char *) tensor, sizeof(it->second.second)) != 0) {
        buf_ctx->split_state_cache.clear();
        it = buf_ctx->split_state_cache.end();
    }

    if (it == buf_ctx->split_state_cache.end()) {
        buf_ctx->split_state_cache[key].first = calculate_split_state();
        memcpy(buf_ctx->split_state_cache[key].second, tensor, sizeof(buf_ctx->split_state_cache[key].second));
        if (buf_ctx->debug > 0) {
            std::string srcs_info;
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                if (!srcs_info.empty()) {
                    srcs_info += ", ";
                }
                const ggml_backend_meta_split_state split_state =
                        ggml_backend_meta_get_split_state(tensor->src[i], true);
                GGML_ASSERT(split_state.n_segments == 1);
                const char * axis_name = ggml_backend_meta_split_axis_name(split_state.axis);
                std::string ne_info;
                for (size_t j = 0; j < n_bufs; j++) {
                    if (!ne_info.empty()) {
                        ne_info += ", ";
                    }
                    ne_info += std::to_string(split_state.ne[j]) + "x" + std::to_string(split_state.nr[0]);
                }
                srcs_info += std::string(tensor->src[i]->name) + "[" + ggml_op_name(tensor->src[i]->op) + ", " + axis_name + ", {" + ne_info + "}]";
            }
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                const ggml_backend_meta_split_state & ss = buf_ctx->split_state_cache[key].first;
                ne_info += std::to_string(ss.ne[j]) + "x" + std::to_string(ss.nr[0]);
            }
            GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
                ggml_backend_meta_split_axis_name(buf_ctx->split_state_cache[key].first.axis), ne_info.c_str());
        }
    }

    ggml_backend_meta_split_state ret = buf_ctx->split_state_cache[key].first;
    GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_NONE);
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    return ret;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    return ggml_backend_meta_get_split_state(buf_ctx->get_simple_tensor_container(tensor), tensor, assume_sync);
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(stc, tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.n_segments <= 16);

    int split_dim = split_state.axis;
    int64_t ne[GGML_MAX_DIMS];
    size_t  nb[GGML_MAX_DIMS];
    for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
        ne[k] = tensor->ne[k];
        nb[k] = tensor->nb[k];
    }

    std::vector<ggml_tensor *> simple_tensors;
    simple_tensors.reserve(n_simple_bufs);
    for (size_t j = 0; j < n_simple_bufs; j++) {
        ggml_context          * simple_ctx = stc.ctxs[j].get();
        ggml_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        if ((simple_buf != nullptr) && ggml_backend_buffer_is_multi_buffer(simple_buf)) {
            // see https://github.com/ggml-org/llama.cpp/issues/22197
            GGML_ABORT("multi buffers are not supported by the meta backend");
        }

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ne[split_dim] = 0;
            for (size_t s = 0; s < split_state.n_segments; s++) {
                ne[split_dim] += split_state.ne[s*n_simple_bufs + j] * split_state.nr[s];
            }
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                if (tensor->nb[i] > tensor->nb[split_dim]) {
                    nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }

        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        const char * moe_expert_split_env = std::getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
        const bool moe_expert_shard = moe_expert_split_env != nullptr &&
                std::strcmp(moe_expert_split_env, "1") == 0 &&
                split_state.axis == GGML_BACKEND_SPLIT_AXIS_2 && tensor->ne[3] == 1 &&
                tensor->ne[2] > 1 && std::strstr(tensor->name, "_exps.weight") != nullptr;
        if (moe_expert_shard) {
            GGML_ASSERT(split_state.n_segments == 1 && split_state.nr[0] == 1);
            int64_t expert_base = 0;
            for (size_t k = 0; k < j; ++k) {
                expert_base += split_state.ne[k];
            }
            GGML_ASSERT(expert_base >= 0 && expert_base <= INT32_MAX);
            GGML_ASSERT(split_state.ne[j] >= 0 && expert_base + split_state.ne[j] <= tensor->ne[2]);
            const int32_t expert_base_i32 = (int32_t) expert_base;
            // Weight tensors are GGML_OP_NONE and have no operator parameters.
            // Store the global expert origin on each physical shard for local
            // MUL_MAT_ID kernels; the logical GGUF tensor remains unchanged.
            memcpy(t_ij->op_params, &expert_base_i32, sizeof(expert_base_i32));
            const char * trace = std::getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT_TRACE");
            if (trace != nullptr && trace[0] != '\0' && trace[0] != '0') {
                std::fprintf(stderr,
                    "[ggml-meta] MoE expert shard tensor=%s backend=%zu base=%lld count=%lld total=%lld\n",
                    tensor->name, j, (long long) expert_base,
                    (long long) split_state.ne[j], (long long) tensor->ne[2]);
            }
        }
        const char * simple_tensor_name = tensor->name;
        const char * hybrid_split = getenv("LLAMA_CPU_GPU_TENSOR_SPLIT");
        if (hybrid_split != nullptr && hybrid_split[0] != '\0' &&
                split_state.axis == GGML_BACKEND_SPLIT_AXIS_1 &&
                tensor->type == GGML_TYPE_PQ2_0 && strcmp(tensor->name, "token_embd.weight") == 0) {
            const ggml_backend_buffer_type_t simple_buft =
                    ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_get_type(tensor->buffer), j);
            const ggml_backend_dev_t simple_dev = ggml_backend_buft_get_device(simple_buft);
            if (simple_dev != nullptr &&
                    ggml_backend_dev_type(simple_dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                // The tied LM-head and input embedding share the GGUF name,
                // but only the LM-head shard enters PQ2 MUL_MAT. Give that
                // physical shard a distinct dispatch name so CUDA pair-v6
                // repacks it while leaving the input embedding in its source
                // layout. The logical tensor name remains unchanged for load
                // mapping and the CPU sidecar.
                simple_tensor_name = "output.weight";
            }
        }
        ggml_set_name(t_ij, simple_tensor_name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (t_ij->view_src != nullptr && ggml_backend_buffer_is_meta(t_ij->view_src->buffer)) {
            t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
            if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
                GGML_ASSERT(tensor->ne[split_dim] != 0);
                const int split_dim_view_src = ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis;
                GGML_ASSERT(split_dim_view_src >= 0 && split_dim_view_src < GGML_MAX_DIMS);

                // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                bool split_internal_offset = t_ij->view_offs <= tensor->view_src->nb[split_dim_view_src];
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                    if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                        split_internal_offset = true;
                        break;
                    }
                }
                if (!split_internal_offset) {
                    t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
        } else if (simple_buf != nullptr) {
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }
        const int state_status = buf_ctx->tensor_state_clone_callback == nullptr ? 0 :
                buf_ctx->tensor_state_clone_callback(tensor, t_ij,
                        ggml_backend_meta_buft_simple_buft(
                                ggml_backend_buffer_get_type(tensor->buffer), j),
                        buf_ctx->tensor_state_callback_userdata);
        if (state_status < 0) {
            GGML_ABORT("Meta backend cannot preserve backend tensor state for %s (status=%d, split_axis=%d, local_shape=%lldx%lldx%lld)",
                    tensor->name, state_status, split_dim,
                    (long long) t_ij->ne[0], (long long) t_ij->ne[1], (long long) t_ij->ne[2]);
        }
        t_ij->extra = tensor->extra;
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (t_ij->src[i] != nullptr && ggml_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = ggml_backend_meta_buffer_simple_tensor(tensor->src[i], j);
            }
        }

        // For a feature-sharded hidden vector, the per-device MUL result is
        // also sharded. Slice the mirrored Hadamard sign vector to the same
        // feature range so the local elementwise operation sees matching
        // shapes. The source sign data stays a tiny replicated constant; the
        // model matrices themselves remain partitioned.
        if (tensor->op == GGML_OP_MUL && tensor->src[0] != nullptr && tensor->src[1] != nullptr &&
                std::string(tensor->src[1]->name).rfind("prism.hadamard.signs.", 0) == 0 &&
                split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                ggml_backend_buffer_is_meta(tensor->src[1]->buffer) &&
                ggml_backend_meta_get_split_state(stc, tensor->src[1], /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            int64_t offset = 0;
            for (size_t k = 0; k < j; k++) {
                for (size_t s = 0; s < split_state.n_segments; s++) {
                    offset += split_state.ne[s*n_simple_bufs + k] * split_state.nr[s];
                }
            }
            ggml_tensor * signs = ggml_backend_meta_buffer_simple_tensor(tensor->src[1], j);
            t_ij->src[1] = ggml_view_1d(simple_ctx, signs, t_ij->ne[0], offset * ggml_element_size(signs));
        }

        // In Qwen3.5 Mamba, SWIGLU combines the head-sharded SSM_SCAN result
        // with z from the replicated ssm_in projection. Give each device a
        // view of the matching z heads; the CUDA GLU kernel handles the
        // resulting per-token stride when the batch has multiple tokens.
        if (tensor->op == GGML_OP_GLU && tensor->src[0] != nullptr && tensor->src[1] != nullptr &&
                std::strncmp(tensor->src[1]->name, "mamba2_y_add_d", 14) == 0 &&
                split_state.axis == GGML_BACKEND_SPLIT_AXIS_1 && split_state.n_segments == 1 &&
                split_state.nr[0] == 1 &&
                ggml_are_same_shape(tensor, tensor->src[0]) &&
                ggml_are_same_shape(tensor, tensor->src[1]) &&
                ggml_backend_buffer_is_meta(tensor->src[0]->buffer) &&
                ggml_backend_buffer_is_meta(tensor->src[1]->buffer) &&
                ggml_backend_meta_get_split_state(stc, tensor->src[0], /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                ggml_backend_meta_get_split_state(stc, tensor->src[1], /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_1) {
            int64_t head_offset = 0;
            for (size_t k = 0; k < j; ++k) {
                head_offset += split_state.ne[k] * split_state.nr[0];
            }
            ggml_tensor * z_full = ggml_backend_meta_buffer_simple_tensor(tensor->src[0], j);
            t_ij->src[0] = ggml_view_4d(simple_ctx, z_full,
                    t_ij->ne[0], t_ij->ne[1], t_ij->ne[2], t_ij->ne[3],
                    z_full->nb[1], z_full->nb[2], z_full->nb[3],
                    (size_t) head_offset * z_full->nb[1]);
        }

        if (tensor->op == GGML_OP_MUL && tensor->src[0] != nullptr && tensor->src[1] != nullptr &&
                split_state.axis == GGML_BACKEND_SPLIT_AXIS_1 && split_state.n_segments == 1 &&
                split_state.nr[0] == 1 && ggml_backend_buffer_is_meta(tensor->src[1]->buffer) &&
                ggml_backend_meta_get_split_state(stc, tensor->src[1], /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                (tensor->src[1]->ne[0] == 1 || tensor->src[1]->ne[0] == tensor->ne[0]) &&
                tensor->src[1]->ne[1] == tensor->ne[1] && tensor->src[1]->ne[2] == 1 &&
                tensor->src[1]->ne[3] == 1 && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
                ggml_is_contiguous(tensor->src[1]) &&
                t_ij->ne[1] > 0) {
            int64_t head_offset = 0;
            for (size_t k = 0; k < j; ++k) {
                head_offset += split_state.ne[k];
            }
            ggml_tensor * d = ggml_backend_meta_buffer_simple_tensor(tensor->src[1], j);
            t_ij->src[1] = ggml_view_2d(simple_ctx, d, d->ne[0], t_ij->ne[1], d->nb[1], head_offset * d->nb[1]);
        }

        // In ADD(x, bias), x may be mirrored while the 1-D feature bias is
        // sharded. Slice x along the bias/output feature range so each local
        // ADD consumes matching shapes instead of the full replicated matrix.
        if (tensor->op == GGML_OP_ADD && tensor->src[0] != nullptr && tensor->src[1] != nullptr &&
                split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                ggml_backend_buffer_is_meta(tensor->src[0]->buffer) &&
                ggml_backend_buffer_is_meta(tensor->src[1]->buffer) &&
                ggml_backend_meta_get_split_state(stc, tensor->src[0], /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                ggml_backend_meta_get_split_state(stc, tensor->src[1], /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                ggml_is_contiguous(tensor->src[0]) &&
                tensor->src[0]->ne[0] == tensor->ne[0] && tensor->src[0]->ne[1] == tensor->ne[1] &&
                tensor->src[0]->ne[2] == 1 && tensor->src[0]->ne[3] == 1 &&
                tensor->src[1]->ne[0] == tensor->ne[0] && tensor->src[1]->ne[1] == 1 &&
                tensor->src[1]->ne[2] == 1 && tensor->src[1]->ne[3] == 1 &&
                tensor->ne[2] == 1 && tensor->ne[3] == 1) {
            const ggml_backend_meta_split_state bias_split =
                    ggml_backend_meta_get_split_state(stc, tensor->src[1], /*assume_sync =*/ true);
            int64_t row_offset = 0;
            for (size_t k = 0; k < j; ++k) {
                for (size_t s = 0; s < bias_split.n_segments; ++s) {
                    row_offset += bias_split.ne[s*n_simple_bufs + k] * bias_split.nr[s];
                }
            }
            ggml_tensor * replicated = ggml_backend_meta_buffer_simple_tensor(tensor->src[0], j);
            t_ij->src[0] = ggml_view_2d(simple_ctx, replicated, t_ij->ne[0], t_ij->ne[1],
                    replicated->nb[1], (size_t) row_offset * replicated->nb[0]);
        }

        simple_tensors.push_back(t_ij);
    }

    // If one of the sources has a zero-sized slice, disable the computation:
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }

        const ggml_backend_meta_split_state split_state_src = ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis < 0 || split_state_src.axis >= GGML_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    stc.simple_tensors[tensor] = simple_tensors;

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    buf_ctx->stc_compute_index = buf_ctx->stc_compute_index_next;
    return ggml_backend_meta_buffer_init_tensor_impl(buf_ctx->get_simple_tensor_container(tensor), tensor);
}

static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    const char * moe_expert_split_env = std::getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
    const bool moe_axis2_expert = moe_expert_split_env != nullptr &&
            std::strcmp(moe_expert_split_env, "1") == 0 &&
            std::strstr(tensor->name, "_exps.weight") != nullptr && tensor->ne[2] > 1;
    if (moe_axis2_expert && split_state.axis == GGML_BACKEND_SPLIT_AXIS_2 && tensor->ne[3] == 1 &&
            split_state.n_segments == 1 && split_state.nr[0] == 1) {
        const size_t expert_stride = tensor->nb[2];
        const size_t total_bytes = size_t(tensor->ne[2]) * expert_stride;
        GGML_ASSERT(total_bytes == ggml_nbytes(tensor));
        GGML_ASSERT(offset <= total_bytes && size <= total_bytes - offset);
        size_t global_offset = 0;
        for (size_t j = 0; j < n_bufs; ++j) {
            const size_t local_bytes = size_t(split_state.ne[j]) * expert_stride;
            const size_t begin = std::max(offset, global_offset);
            const size_t end = std::min(offset + size, global_offset + local_bytes);
            if (begin < end) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                GGML_ASSERT(simple_tensor->nb[2] == expert_stride);
                ggml_backend_tensor_memset(simple_tensor, value,
                        begin - global_offset, end - begin);
            }
            global_offset += local_bytes;
        }
        GGML_ASSERT(global_offset == total_bytes);
        return;
    }

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        for (int64_t row = 0; row < row_count; row++) {
                            ggml_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1], nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        ggml_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    ggml_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    const char * moe_expert_split_env = std::getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
    const bool moe_axis2_expert = moe_expert_split_env != nullptr &&
            std::strcmp(moe_expert_split_env, "1") == 0 &&
            std::strstr(tensor->name, "_exps.weight") != nullptr && tensor->ne[2] > 1;
    if (moe_axis2_expert && split_state.axis == GGML_BACKEND_SPLIT_AXIS_2 && tensor->ne[3] == 1 &&
            split_state.n_segments == 1 && split_state.nr[0] == 1) {
        const size_t expert_stride = tensor->nb[2];
        const size_t total_bytes = size_t(tensor->ne[2]) * expert_stride;
        GGML_ASSERT(total_bytes == ggml_nbytes(tensor));
        GGML_ASSERT(offset <= total_bytes && size <= total_bytes - offset);
        size_t global_offset = 0;
        for (size_t j = 0; j < n_bufs; ++j) {
            const size_t local_bytes = size_t(split_state.ne[j]) * expert_stride;
            const size_t begin = std::max(offset, global_offset);
            const size_t end = std::min(offset + size, global_offset + local_bytes);
            if (begin < end) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                GGML_ASSERT(simple_tensor->nb[2] == expert_stride);
                ggml_backend_tensor_set(simple_tensor,
                        (const char *) data + (begin - offset), begin - global_offset, end - begin);
            }
            global_offset += local_bytes;
        }
        GGML_ASSERT(global_offset == total_bytes);
        return;
    }

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_set(simple_tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    const char * strided_axis2_gather_env = std::getenv("GGML_META_STRIDED_AXIS2_GATHER");
    // A permuted activation may be split along axis 2 while retaining a
    // contiguous axis 0. Reassemble its strided rows in the original view
    // layout instead of requiring the whole Meta tensor to be contiguous.
    if (strided_axis2_gather_env != nullptr && std::strcmp(strided_axis2_gather_env, "1") == 0 &&
            !ggml_is_contiguous(tensor) && split_state.axis == GGML_BACKEND_SPLIT_AXIS_2 &&
            split_state.n_segments == 1 && split_state.nr[0] == 1 &&
            tensor->nb[0] == ggml_type_size(tensor->type)) {
        const size_t row_bytes = size_t(tensor->ne[0]) * tensor->nb[0];
        const size_t tensor_bytes = ggml_nbytes(tensor);
        GGML_ASSERT(offset <= tensor_bytes && size <= tensor_bytes - offset);
        int64_t axis_start = 0;
        for (size_t j = 0; j < n_bufs; ++j) {
            const int64_t axis_count = split_state.ne[j];
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
            GGML_ASSERT(simple_tensor != nullptr && simple_tensor->ne[2] == axis_count);
            for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3) {
                for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1) {
                    for (int64_t i2 = 0; i2 < axis_count; ++i2) {
                        const size_t source_offset = size_t(i3) * simple_tensor->nb[3] +
                                size_t(i2) * simple_tensor->nb[2] + size_t(i1) * simple_tensor->nb[1];
                        const size_t destination_offset = size_t(i3) * tensor->nb[3] +
                                size_t(axis_start + i2) * tensor->nb[2] + size_t(i1) * tensor->nb[1];
                        const size_t begin = std::max(offset, destination_offset);
                        const size_t end = std::min(offset + size, destination_offset + row_bytes);
                        if (begin < end) {
                            ggml_backend_tensor_get(simple_tensor,
                                    (char *) data + (begin - offset),
                                    source_offset + (begin - destination_offset), end - begin);
                        }
                    }
                }
            }
            axis_start += axis_count;
        }
        GGML_ASSERT(axis_start == tensor->ne[2]);
        return;
    }
    if (!ggml_is_contiguous(tensor) && split_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        GGML_ABORT("cannot gather non-contiguous Meta tensor: name=%s op=%s type=%s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] split=%s segments=%u",
                tensor->name, ggml_op_name(tensor->op), ggml_type_name(tensor->type),
                (long long) tensor->ne[0], (long long) tensor->ne[1],
                (long long) tensor->ne[2], (long long) tensor->ne[3],
                tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3],
                ggml_backend_meta_split_axis_name(split_state.axis), split_state.n_segments);
    }

    const char * moe_expert_split_env = std::getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
    const bool moe_axis2_expert = moe_expert_split_env != nullptr &&
            std::strcmp(moe_expert_split_env, "1") == 0 &&
            std::strstr(tensor->name, "_exps.weight") != nullptr && tensor->ne[2] > 1;
    if (moe_axis2_expert && split_state.axis == GGML_BACKEND_SPLIT_AXIS_2 && tensor->ne[3] == 1 &&
            split_state.n_segments == 1 && split_state.nr[0] == 1) {
        const size_t expert_stride = tensor->nb[2];
        const size_t total_bytes = size_t(tensor->ne[2]) * expert_stride;
        GGML_ASSERT(total_bytes == ggml_nbytes(tensor));
        GGML_ASSERT(offset <= total_bytes && size <= total_bytes - offset);
        size_t global_offset = 0;
        for (size_t j = 0; j < n_bufs; ++j) {
            const size_t local_bytes = size_t(split_state.ne[j]) * expert_stride;
            const size_t begin = std::max(offset, global_offset);
            const size_t end = std::min(offset + size, global_offset + local_bytes);
            if (begin < end) {
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                GGML_ASSERT(simple_tensor->nb[2] == expert_stride);
                ggml_backend_tensor_get(simple_tensor,
                        (char *) data + (begin - offset), begin - global_offset, end - begin);
            }
            global_offset += local_bytes;
        }
        GGML_ASSERT(global_offset == total_bytes);
        return;
    }

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++){
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get(simple_tensor, data, offset, size);
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    const size_t n_buffers = ggml_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        ggml_backend_buffer_clear(ggml_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        ggml_backend_buffer_reset(ggml_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
};

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    const ggml_init_params params = {
        /*.mem_size   =*/ 1024*1024*ggml_tensor_overhead(), // FIXME
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute_0(params, n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_1(params, n_simple_bufts);

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        bufs.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size));
        GGML_ASSERT(bufs.back() != nullptr);
        max_size = std::max(max_size, ggml_backend_buffer_get_size(bufs.back()));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, bufs);

    return ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
}

struct ggml_backend_buffer * ggml_backend_meta_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    ggml_context * logical_ctx = ctx;
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    constexpr size_t compute_headroom = 16; // Maximum number of views per statically allocated tensor that can be created between evals.
    const ggml_init_params params_static = {
        /*.mem_size   =*/ ggml_get_mem_size(ctx),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const ggml_init_params params_compute = {
        /*.mem_size   =*/ compute_headroom*ggml_get_mem_size(ctx),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static   (params_static,  n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_0(params_compute, n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_1(params_compute, n_simple_bufts);

    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, bufs);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        t->buffer = meta_buf;
        ggml_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, t);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
        // For those edge cases, allocate a dummy buffer instead.
        bool any_nonzero_slice = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_nelements(t) != 0) {
                any_nonzero_slice = true;
                break;
            }
        }
        if (any_nonzero_slice) {
            meta_buf_ctx->bufs[i].reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
        } else {
            meta_buf_ctx->bufs[i].reset(ggml_backend_buft_alloc_buffer(simple_buft, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = meta_buf_ctx->bufs[i].get();
            }
        }
        GGML_ASSERT(meta_buf_ctx->bufs[i]);
        meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));

        // Optional audit trace for physical tensor placement. This is deliberately
        // disabled unless explicitly requested and does not affect allocation or
        // execution decisions.
        const char * placement_trace = getenv("GGML_META_TENSOR_PLACEMENT_TRACE");
        if (placement_trace != nullptr && placement_trace[0] != '\0' && strcmp(placement_trace, "0") != 0) {
            const char * buffer_name = ggml_backend_buffer_name(meta_buf_ctx->bufs[i].get());
            fprintf(stderr, "META_PLACEMENT_DEVICE index=%zu buft=%s buffer=%s bytes=%zu\n",
                    i, ggml_backend_buft_name(simple_buft), buffer_name,
                    ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
            for (ggml_tensor * logical = ggml_get_first_tensor(logical_ctx); logical != nullptr; logical = ggml_get_next_tensor(logical_ctx, logical)) {
                ggml_tensor * physical = ggml_backend_meta_buffer_simple_tensor(logical, i);
                if (physical == nullptr) {
                    continue;
                }
                const ggml_backend_meta_split_state ss =
                        ggml_backend_meta_get_split_state(meta_buf_ctx->stc_static, logical, /*assume_sync =*/ true);
                fprintf(stderr,
                        "META_PLACEMENT_TENSOR device=%zu buffer=%s name=%s type=%s axis=%s ne=%lld,%lld,%lld,%lld bytes=%zu segments=",
                        i, physical->buffer != nullptr ? ggml_backend_buffer_name(physical->buffer) : "unbound",
                        logical->name, ggml_type_name(logical->type), ggml_backend_meta_split_axis_name(ss.axis),
                        (long long) physical->ne[0], (long long) physical->ne[1],
                        (long long) physical->ne[2], (long long) physical->ne[3], ggml_nbytes(physical));
                for (size_t segment = 0; segment < ss.n_segments; segment++) {
                    if (segment != 0) {
                        fputc(',', stderr);
                    }
                    fprintf(stderr, "%lld", (long long) ss.ne[segment * n_simple_bufts + i]);
                }
                fputc('\n', stderr);
            }
        }
    }
    return meta_buf;
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

struct ggml_backend_meta_context {
    struct cgraph_config {
        ggml_cgraph * cgraph_main = nullptr;
        int           offset      = 0; // Node offset vs. original graph

        std::vector<ggml_cgraph *> cgraphs_aux;
    };
    struct backend_config {
        ggml_backend_t backend;

        std::vector<cgraph_config>           cgraphs;
        std::vector<ggml_tensor *>           nodes;
        std::vector<ggml_backend_buffer_ptr> bufs;

        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    std::string                 name;
    std::vector<backend_config> backend_configs;
    ggml_context_ptr            ctx;
    std::vector<ggml_cgraph *>  cgraphs_aux;
    std::vector<ggml_tensor *>  nodes_aux;
    size_t                      n_reduce_steps;
    int                         max_nnodes    = 0;
    size_t                      max_tmp_size  = 0;
    size_t                      max_subgraphs = 0;
    size_t                      n_subgraphs   = 0;
    std::vector<bool>            subgraph_allreduce;
    std::vector<std::vector<int>> subgraph_mirror_sync_nodes;
    uint64_t                    uid           = 0;

    void *                               comm_ctx       = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce = nullptr;
    std::vector<float>                   hybrid_reduce_buffer;
    bool                                 hybrid_reduce_buffer_pinned = false;
    void (*hybrid_reduce_buffer_unregister)(void *) = nullptr;
    struct expert_input_stage {
        std::vector<uint8_t> bytes;
        bool pinned = false;
        void (*unregister_buffer)(void *) = nullptr;
        ggml_backend_event_t event = nullptr;
        bool event_recorded = false;
    };
    std::array<expert_input_stage, 2> expert_input_stages;
    size_t expert_input_stage_sequence = 0;

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) {
        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            simple_backends.push_back(ggml_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
        }
        name += ")";

        if (n_devs > 1) {
            ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
        }
        if (comm_ctx != nullptr) {
            comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_tensor");
            GGML_ASSERT(comm_allreduce != nullptr);
        }
    }

    ~ggml_backend_meta_context() {
        for (auto & stage : expert_input_stages) {
            if (stage.event_recorded && stage.event != nullptr) {
                ggml_backend_event_synchronize(stage.event);
            }
            if (stage.pinned && stage.unregister_buffer != nullptr) {
                stage.unregister_buffer(stage.bytes.data());
            }
            if (stage.event != nullptr) {
                ggml_backend_event_free(stage.event);
            }
        }
        if (hybrid_reduce_buffer_pinned && hybrid_reduce_buffer_unregister != nullptr) {
            hybrid_reduce_buffer_unregister(hybrid_reduce_buffer.data());
        }
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_configs[0].backend)), "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        for (auto & bc : backend_configs) {
            ggml_backend_free(bc.backend);
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                bool skip_cpu_pq2_copy = false;
                if (tensor->type == GGML_TYPE_PQ2_0 && offset == 0 && size == ggml_nbytes(tensor) &&
                        ggml_backend_dev_type(ggml_backend_get_device(simple_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    ggml_backend_dev_t cpu_dev = ggml_backend_get_device(simple_backend);
                    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
                    using tensor_supported_fn = bool (*)(const char *, int64_t, int64_t);
                    auto supported = reinterpret_cast<tensor_supported_fn>(
                        ggml_backend_reg_get_proc_address(cpu_reg, "ggml_ternary4_tensor_supported"));
                    const char * sidecar = std::getenv("GGML_CPU_TERNARY4_SIDECAR");
                    const char * prefix_rows = std::getenv("GGML_CPU_TERNARY4_PREFIX_ROWS");
                    if (supported && sidecar && sidecar[0] && prefix_rows && std::strcmp(prefix_rows, "1") == 0) {
                        skip_cpu_pq2_copy = supported(tensor->name, simple_tensor->ne[0], simple_tensor->ne[1]);
                    }
                }
                if (skip_cpu_pq2_copy) {
                    // The CPU indexed executor reads this prefix from its
                    // mapped sidecar. Leave the unused native PQ2 CPU shard
                    // untouched; the GPU shard is still copied normally.
                    offset_j += chunk_size_j;
                    continue;
                }
                ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_tensor_set_async(
                    ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, (char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
}

static uint64_t ggml_backend_meta_hash_bytes(const void * data, size_t size) {
    uint64_t hash = UINT64_C(1469598103934665603);
    const uint8_t * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    static const bool profile_meta = std::getenv("GGML_META_PROFILE") != nullptr;
    uint64_t profile_cpu_us = 0;
    uint64_t profile_reduce_us = 0;
    uint64_t profile_hybrid_reduce_us = 0;
    uint64_t profile_hybrid_wait_us = 0;
    uint64_t profile_moe_route_gather_us = 0;
    uint64_t profile_single_owner_copy_us = 0;
    uint64_t profile_expert_input_sync_us = 0;
    uint64_t profile_expert_input_stage_wait_us = 0;
    size_t profile_reduce_calls = 0;
    size_t profile_hybrid_reduce_calls = 0;
    size_t profile_moe_route_gather_calls = 0;
    size_t profile_moe_route_gather_bytes = 0;
    size_t profile_single_owner_copy_calls = 0;
    size_t profile_single_owner_copy_bytes = 0;
    size_t profile_single_owner_async_copy_calls = 0;
    size_t profile_single_owner_async_copy_bytes = 0;
    uint64_t profile_single_owner_async_copy_enqueue_us = 0;
    size_t profile_expert_input_sync_calls = 0;
    size_t profile_expert_input_sync_bytes = 0;
    size_t profile_expert_input_async_calls = 0;
    size_t profile_expert_input_async_bytes = 0;
    uint64_t profile_expert_input_async_enqueue_us = 0;
    const auto profile_graph_start = profile_meta ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const char * expert_input_async_env = std::getenv("GGML_META_EXPERT_INPUT_ASYNC");
    const bool expert_input_async_enabled = expert_input_async_env != nullptr &&
            expert_input_async_env[0] != '\0' && expert_input_async_env[0] != '0';

    auto prepare_expert_input_stage = [&](size_t slot_index, size_t required_bytes,
                                          ggml_backend_t gpu_backend) -> bool {
        GGML_ASSERT(slot_index < backend_ctx->expert_input_stages.size());
        auto & stage = backend_ctx->expert_input_stages[slot_index];
        if (stage.event_recorded) {
            const auto wait_start = profile_meta ? std::chrono::steady_clock::now()
                                                 : std::chrono::steady_clock::time_point{};
            if (stage.event != nullptr) {
                ggml_backend_event_synchronize(stage.event);
            } else {
                ggml_backend_synchronize(gpu_backend);
            }
            if (profile_meta) {
                profile_expert_input_stage_wait_us += std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - wait_start).count();
            }
            stage.event_recorded = false;
        }
        if (stage.bytes.size() < required_bytes) {
            if (stage.pinned && stage.unregister_buffer != nullptr) {
                stage.unregister_buffer(stage.bytes.data());
                stage.pinned = false;
                stage.unregister_buffer = nullptr;
            }
            stage.bytes.resize(required_bytes);
        }
        if (stage.event == nullptr) {
            stage.event = ggml_backend_event_new(ggml_backend_get_device(gpu_backend));
        }
        if (!stage.pinned) {
            ggml_backend_reg_t gpu_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(gpu_backend));
            using register_host_buffer_rw_t = bool (*)(void *, size_t);
            using unregister_host_buffer_rw_t = void (*)(void *);
            auto register_rw = reinterpret_cast<register_host_buffer_rw_t>(
                    ggml_backend_reg_get_proc_address(gpu_reg, "ggml_backend_register_host_buffer_rw"));
            auto unregister_rw = reinterpret_cast<unregister_host_buffer_rw_t>(
                    ggml_backend_reg_get_proc_address(gpu_reg, "ggml_backend_unregister_host_buffer_rw"));
            if (register_rw == nullptr || unregister_rw == nullptr || stage.bytes.empty() ||
                    !register_rw(stage.bytes.data(), stage.bytes.size())) {
                return false;
            }
            stage.pinned = true;
            stage.unregister_buffer = unregister_rw;
        }
        return stage.event != nullptr;
    };

    // If the previous cgraph had a defined UID it can be used to skip rebuilding the subgraphs per simple backend.
    const bool needs_rebuild = (cgraph->uid == 0) || (cgraph->uid != backend_ctx->uid);

    bool max_nnodes_raised = false;
    if (cgraph->n_nodes > backend_ctx->max_nnodes) {
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            bcj.nodes.resize(cgraph->n_nodes);
            bcj.cgraphs.resize(cgraph->n_nodes);
        }
        backend_ctx->max_nnodes = cgraph->n_nodes;
        max_nnodes_raised = true;
        assert(needs_rebuild);
    }

    if (needs_rebuild) {
        std::set<ggml_backend_buffer_t> used_buffers;
        for (int i = 0; i < cgraph->n_leafs; i++) {
            if (ggml_backend_buffer_is_meta(cgraph->leafs[i]->buffer)) {
                used_buffers.emplace(cgraph->leafs[i]->buffer);
            }
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            if (ggml_backend_buffer_is_meta(cgraph->nodes[i]->buffer)) {
                used_buffers.emplace(cgraph->nodes[i]->buffer);
            }
        }
        for (ggml_backend_buffer_t buf : used_buffers) {
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buf->context;
            buf_ctx->stc_compute_index_next = buf_ctx->stc_compute_index ^ 1;
            ggml_backend_meta_simple_tensor_container & stc = buf_ctx->stc_compute[buf_ctx->stc_compute_index_next];
            for (ggml_context_ptr & ctx : stc.ctxs) {
                ggml_reset(ctx.get());
            }
            stc.simple_tensors.clear();
        }
        size_t n_subgraphs  = 0;
        size_t max_tmp_size = 0;
        std::vector<bool> subgraph_allreduce;
        std::vector<std::vector<int>> subgraph_mirror_sync_nodes;

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (node->view_src != nullptr && node->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(node->view_src->buffer)) {
                    // FIXME s_copy_main is on the CPU and its view seems to be incorrectly added to the graph nodes.
                    // For regular usage this doesn't matter since it's a noop but trying to call ggml_backend_meta_buffer_simple_tensor results in a crash.
                    bcj.nodes[i] = node;
                    continue;
                }
                bcj.nodes[i] = ggml_backend_meta_buffer_simple_tensor(node, j);
                GGML_ASSERT(bcj.nodes[i]);
            }
        }

        {
            // Distributed matrix shards consume the same logical activation.
            // MIRRORED nodes can be recomputed independently by CPU and CUDA;
            // model-specific ordinary ops can therefore produce different
            // activation bits even when each matrix kernel is exact. Split
            // immediately after each replicated MUL_MAT/MUL_MAT_ID input
            // producer and copy the CPU's canonical input (and MMID route IDs)
            // to CUDA before launching the corresponding matrix-shard graph.
            std::vector<std::vector<int>> mirror_sync_nodes_after(cgraph->n_nodes);
            const char * expert_split_env = std::getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
            const bool sync_expert_inputs = expert_split_env != nullptr &&
                    std::strcmp(expert_split_env, "1") == 0 && n_backends == 2;
            size_t gpu_backend_index = n_backends;
            if (sync_expert_inputs) {
                for (size_t j = 0; j < n_backends; ++j) {
                    if (ggml_backend_dev_type(ggml_backend_get_device(backend_ctx->backend_configs[j].backend)) ==
                            GGML_BACKEND_DEVICE_TYPE_GPU) {
                        gpu_backend_index = j;
                        break;
                    }
                }
            }
            auto gpu_has_split_data = [&](const ggml_backend_meta_split_state & state) {
                if (gpu_backend_index >= n_backends || state.axis < 0 || state.axis >= GGML_MAX_DIMS) {
                    return false;
                }
                for (size_t segment = 0; segment < state.n_segments; ++segment) {
                    if (state.ne[segment*n_backends + gpu_backend_index] > 0) {
                        return true;
                    }
                }
                return false;
            };
            auto find_graph_node = [&](const ggml_tensor * needle) -> int {
                for (int node_index = 0; node_index < cgraph->n_nodes; ++node_index) {
                    if (cgraph->nodes[node_index] == needle) return node_index;
                }
                return -1;
            };
            if (sync_expert_inputs) {
                for (int node_index = 0; node_index < cgraph->n_nodes; ++node_index) {
                    ggml_tensor * node = cgraph->nodes[node_index];
                    if ((node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) ||
                            node->src[0] == nullptr || node->src[1] == nullptr) {
                        continue;
                    }
                    const ggml_backend_meta_split_state weights_state =
                            ggml_backend_meta_get_split_state(node->src[0], false);
                    const ggml_backend_meta_split_state input_state =
                            ggml_backend_meta_get_split_state(node->src[1], false);
                    const bool expert_mmid = node->op == GGML_OP_MUL_MAT_ID && node->src[2] != nullptr &&
                            weights_state.axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                            gpu_has_split_data(weights_state) &&
                            ggml_backend_meta_get_split_state(node->src[2], false).axis ==
                                    GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                    const bool split_mul_mat = node->op == GGML_OP_MUL_MAT &&
                            (weights_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ||
                             weights_state.axis == GGML_BACKEND_SPLIT_AXIS_1) &&
                            gpu_has_split_data(weights_state);
                    if ((!expert_mmid && !split_mul_mat) ||
                            input_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        continue;
                    }
                    const int input_index = find_graph_node(node->src[1]);
                    const int ids_index = expert_mmid ? find_graph_node(node->src[2]) : -1;
                    const int boundary = std::max(input_index, ids_index);
                    if (boundary < 0 || boundary >= node_index) {
                        continue;
                    }
                    auto & sync_nodes = mirror_sync_nodes_after[size_t(boundary)];
                    for (const int source_index : {input_index, ids_index}) {
                        if (source_index >= 0 &&
                                std::find(sync_nodes.begin(), sync_nodes.end(), source_index) == sync_nodes.end()) {
                            sync_nodes.push_back(source_index);
                        }
                    }
                }
            }

            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (ggml_backend_meta_get_split_state(next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                skip_unrelated();
                if (id + 1 >= cgraph->n_nodes) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                            ggml_backend_meta_get_split_state(next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                // Chain of MULs with MIRRORED src[1]
                while (true) {
                    skip_unrelated();
                    if (id + 1 >= cgraph->n_nodes) {
                        return idr;
                    }
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_MUL && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    } else {
                        break;
                    }
                }

                if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];

                if (ggml_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (next->view_src != nullptr && next->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(next->view_src->buffer)) {
                        continue;
                    }
                    if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    if (sum->op != GGML_OP_ADD ||
                            !ggml_are_same_shape(node, other) || node->type != other->type || sum->type != node->type ||
                            !((sum->src[0] == node && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node)) ||
                            ggml_backend_meta_get_split_state(sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        const bool compute       = bcj.nodes[i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = bcj.nodes[i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    return i_other_delayed + 1;
                }
                return i_delayed;
            };

            auto is_host_view = [](const ggml_tensor * node) {
                return node->view_src != nullptr && node->view_src->op == GGML_OP_NONE &&
                        ggml_backend_buffer_is_host(node->view_src->buffer);
            };
            int last_compute_node = cgraph->n_nodes - 1;
            while (last_compute_node >= 0 && is_host_view(cgraph->nodes[last_compute_node])) {
                last_compute_node--;
            }

            int i_start = 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_host_view(node)) {
                    continue;
                }
                const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(node, /*assume_sync =*/ false);
                if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(node));
                }
                const bool mirror_sync_boundary = !mirror_sync_nodes_after[size_t(i)].empty();
                const bool new_subgraph = i == last_compute_node ||
                        split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || mirror_sync_boundary;
                if (!new_subgraph) {
                    continue;
                }

                // The opt-in MoE path reduces per-route down outputs before
                // the original ordered top-k additions. Other partial results
                // keep the strict immediate-reduction behavior by default.
                const char * disable_delayed_allreduce = std::getenv("GGML_META_DISABLE_DELAYED_ALLREDUCE");
                int i_delayed = mirror_sync_boundary || (disable_delayed_allreduce != nullptr &&
                        disable_delayed_allreduce[0] != '\0' && disable_delayed_allreduce[0] != '0'
                    ) ? i : get_i_delayed(i);
                // A delayed reduction cannot cross a CPU-to-CUDA mirror sync:
                // the next expert operation must receive the fully materialized
                // CPU activation and route IDs at that exact graph boundary.
                if (i_delayed > i) {
                    for (int sync_index = i + 1; sync_index <= i_delayed; ++sync_index) {
                        if (!mirror_sync_nodes_after[size_t(sync_index)].empty()) {
                            i_delayed = i;
                            break;
                        }
                    }
                }

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then the nodes until that point also need to have their compute flag disabled.
                if (i_delayed > i) {
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        if ((bcj.nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            for (int ii = i + 1; ii <= i_delayed; ii++) {
                                bcj.nodes[ii]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                            }
                        }
                    }
                }

                const ggml_tensor * delayed_node = cgraph->nodes[i_delayed];
                if (ggml_backend_meta_get_split_state(delayed_node, /*assume_sync =*/ false).axis ==
                        GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(delayed_node));
                }

                i = i_delayed;

                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[n_subgraphs].offset = i_start;
                }
                const ggml_backend_meta_split_state end_state =
                        ggml_backend_meta_get_split_state(cgraph->nodes[i], false);
                subgraph_allreduce.push_back(end_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL);
                subgraph_mirror_sync_nodes.push_back(mirror_sync_nodes_after[size_t(i)]);
                n_subgraphs++;
                i_start = i + 1;
            }
            while (i_start < cgraph->n_nodes) {
                GGML_ASSERT(is_host_view(cgraph->nodes[i_start]));
                i_start++;
            }
            GGML_ASSERT(i_start == cgraph->n_nodes);
        }

        backend_ctx->uid         = cgraph->uid;
        backend_ctx->n_subgraphs = n_subgraphs;
        backend_ctx->subgraph_allreduce = std::move(subgraph_allreduce);
        backend_ctx->subgraph_mirror_sync_nodes = std::move(subgraph_mirror_sync_nodes);

        if (max_tmp_size > backend_ctx->max_tmp_size) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_reduce_steps; i++) {
                    bcj.bufs[i].reset(ggml_backend_alloc_buffer(bcj.backend, max_tmp_size));
                }
            }
            backend_ctx->max_tmp_size = max_tmp_size;
        }

        if (max_nnodes_raised || n_subgraphs > backend_ctx->max_subgraphs) {
            backend_ctx->max_subgraphs = std::max(backend_ctx->max_subgraphs, n_subgraphs);
            const size_t n_nodes_per_device = 3 * backend_ctx->n_reduce_steps; // tmp + ADD (+zeroing) graph per step and device
            const size_t n_cgraphs_per_device = 2 * backend_ctx->n_reduce_steps; // ADD ( + zeroing) graph per step and device
            const size_t mem_per_device_graphs_main = backend_ctx->max_subgraphs*ggml_graph_overhead_custom(backend_ctx->max_nnodes, cgraph->grads);
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*backend_ctx->max_subgraphs*ggml_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*backend_ctx->max_subgraphs*ggml_tensor_overhead();
            const ggml_init_params params = {
                /*.mem_size   =*/ n_backends * (mem_per_device_graphs_main + mem_per_device_graphs_aux + mem_per_device_nodes_aux),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            backend_ctx->ctx.reset(ggml_init(params));
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < n_subgraphs; i++) {
                    bcj.cgraphs[i].cgraph_main = ggml_new_graph_custom(backend_ctx->ctx.get(), cgraph->n_nodes, /*grads =*/ false);
                }
            }
            backend_ctx->cgraphs_aux.resize(n_backends*n_cgraphs_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->cgraphs_aux.size(); k++) {
                backend_ctx->cgraphs_aux[k] = ggml_new_graph_custom(backend_ctx->ctx.get(), 1, cgraph->grads);
            }
            backend_ctx->nodes_aux.resize(n_backends*n_nodes_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->nodes_aux.size(); k++) {
                backend_ctx->nodes_aux[k] = ggml_new_tensor_1d(backend_ctx->ctx.get(), GGML_TYPE_F32, 1);
            }
        }

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                ggml_cgraph * cgraph_ij = bcj.cgraphs[i_graph].cgraph_main;
                const size_t i_node_start = bcj.cgraphs[i_graph].offset;
                const size_t i_node_stop = i_graph + 1 < n_subgraphs ? bcj.cgraphs[i_graph + 1].offset : cgraph->n_nodes;
                cgraph_ij->n_nodes = i_node_stop - i_node_start;
                ggml_hash_set_reset(&cgraph_ij->visited_hash_set);
                for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                    ggml_tensor * node_ij = bcj.nodes[i_node];
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_orig = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                    const size_t hash_pos_ij = ggml_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
                }
                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }
    }

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * ret = backend_ctx->nodes_aux[ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        ggml_cgraph * ret = backend_ctx->cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> ggml_status {
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);
        const char * allreduce_trace = std::getenv("GGML_META_ALLREDUCE_TRACE");
        if (allreduce_trace != nullptr && allreduce_trace[0] != '\0' && allreduce_trace[0] != '0' && n_backends == 2) {
            size_t cpu_index = n_backends;
            size_t gpu_index = n_backends;
            for (size_t j = 0; j < n_backends; ++j) {
                const auto dev_type = ggml_backend_dev_type(
                        ggml_backend_get_device(backend_ctx->backend_configs[j].backend));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) cpu_index = j;
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU) gpu_index = j;
            }
            if (cpu_index < n_backends && gpu_index < n_backends) {
                const auto & cpu_config = backend_ctx->backend_configs[cpu_index];
                const auto & gpu_config = backend_ctx->backend_configs[gpu_index];
                const ggml_cgraph * cpu_graph = cpu_config.cgraphs[i].cgraph_main;
                const ggml_cgraph * gpu_graph = gpu_config.cgraphs[i].cgraph_main;
                const ggml_tensor * cpu_node = cpu_graph->nodes[cpu_graph->n_nodes - 1];
                const ggml_tensor * gpu_node = gpu_graph->nodes[gpu_graph->n_nodes - 1];
                std::fprintf(stderr,
                        "[ggml-meta-allreduce-trace] subgraph=%zu node=%s op=%s type=%s ne=[%lld,%lld,%lld,%lld] bytes=%zu cpu_compute=%d gpu_compute=%d src0=%s\n",
                        i, cpu_node->name, ggml_op_name(cpu_node->op), ggml_type_name(cpu_node->type),
                        (long long) cpu_node->ne[0], (long long) cpu_node->ne[1],
                        (long long) cpu_node->ne[2], (long long) cpu_node->ne[3],
                        ggml_nbytes(cpu_node),
                        (cpu_node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0,
                        (gpu_node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0,
                        cpu_node->src[0] != nullptr ? cpu_node->src[0]->name : "");
            }
        }

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = bcj.cgraphs[i].cgraph_main->nodes[bcj.cgraphs[i].cgraph_main->n_nodes - 1];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            ggml_tensor * node_zero = get_node_aux(node);
            node_zero->op = GGML_OP_SCALE; // FIXME 0.0f * NaN == NaN
            node_zero->src[0] = node;
            ggml_set_op_params_f32(node_zero, 0, 0.0f);
            node_zero->data = node->data;
            node_zero->buffer = node->buffer;
            node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

            step_cgraphs[j] = get_cgraph_aux();
            step_cgraphs[j]->nodes[0] = node_zero;
            step_cgraphs[j]->n_nodes = 1;
            const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            if (allreduce_trace != nullptr && allreduce_trace[0] != '\0' && allreduce_trace[0] != '0') {
                std::fprintf(stderr,
                        "[ggml-meta-allreduce-copy] subgraph=%zu src_backend=%s dst_backend=%s src_data=%p tmp_data=%p bytes=%zu dst_buffer_bytes=%zu\n",
                        i, ggml_backend_name(bcj_src.backend), ggml_backend_name(bcj_dst.backend),
                        node_src->data, node_tmp->data, ggml_nbytes(node_src),
                        ggml_backend_buffer_get_size(node_tmp->buffer));
            }

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
        }

        return GGML_STATUS_SUCCESS;
    };

    // Experimental exact CPU+CUDA reduction for the small F32 partials used by
    // hybrid tensor split. Download the CUDA partial once, sum it into the CPU
    // partial using the same FP32 addition, then upload the identical result.
    // Queue the D2H copy as soon as the CUDA subgraph is submitted, before the
    // synchronous CPU subgraph runs. This lets the copy overlap CPU execution.
    // Keep this opt-in until full-model A/B measurements justify it.
    auto get_hybrid_reduce_tensors = [&](size_t i, ggml_tensor ** cpu_tensor_out,
            ggml_tensor ** gpu_tensor_out) -> bool {
        if (n_backends != 2 || std::getenv("GGML_META_HYBRID_HOST_REDUCE") == nullptr) {
            return false;
        }
        auto & cpu_config = backend_ctx->backend_configs[0];
        auto & gpu_config = backend_ctx->backend_configs[1];
        if (ggml_backend_dev_type(ggml_backend_get_device(cpu_config.backend)) != GGML_BACKEND_DEVICE_TYPE_CPU ||
                ggml_backend_dev_type(ggml_backend_get_device(gpu_config.backend)) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            return false;
        }
        ggml_cgraph * cpu_graph = cpu_config.cgraphs[i].cgraph_main;
        ggml_cgraph * gpu_graph = gpu_config.cgraphs[i].cgraph_main;
        ggml_tensor * cpu_tensor = cpu_graph->nodes[cpu_graph->n_nodes - 1];
        ggml_tensor * gpu_tensor = gpu_graph->nodes[gpu_graph->n_nodes - 1];
        if (cpu_tensor->type != GGML_TYPE_F32 || gpu_tensor->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(cpu_tensor, gpu_tensor) ||
                !ggml_is_contiguous(cpu_tensor) || !ggml_is_contiguous(gpu_tensor) ||
                !(cpu_tensor->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                !(gpu_tensor->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                cpu_tensor->buffer == nullptr || gpu_tensor->buffer == nullptr ||
                cpu_tensor->data == nullptr || ggml_nbytes(cpu_tensor) != ggml_nbytes(gpu_tensor) ||
                (ggml_nbytes(cpu_tensor) % sizeof(float)) != 0 || ggml_nbytes(cpu_tensor) > 65536) {
            return false;
        }
        *cpu_tensor_out = cpu_tensor;
        *gpu_tensor_out = gpu_tensor;
        return true;
    };

    auto single_owner_copy_async = [&](ggml_backend_t gpu_backend, ggml_tensor * src,
            ggml_tensor * dst) -> bool {
        const char * async_env = std::getenv("GGML_META_SINGLE_OWNER_COPY_ASYNC");
        if (async_env == nullptr || std::strcmp(async_env, "1") != 0 ||
                gpu_backend == nullptr || src == nullptr || dst == nullptr || ggml_nbytes(src) == 0) {
            return false;
        }
        const size_t slot_index = backend_ctx->expert_input_stage_sequence++ %
                backend_ctx->expert_input_stages.size();
        const size_t copy_bytes = ggml_nbytes(src);
        if (!prepare_expert_input_stage(slot_index, copy_bytes, gpu_backend)) {
            return false;
        }
        auto & stage = backend_ctx->expert_input_stages[slot_index];
        const auto enqueue_start = profile_meta ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
        std::memcpy(stage.bytes.data(), src->data, copy_bytes);
        ggml_backend_tensor_set_async(gpu_backend, dst, stage.bytes.data(), 0, copy_bytes);
        ggml_backend_event_record(stage.event, gpu_backend);
        stage.event_recorded = true;
        if (profile_meta) {
            profile_single_owner_async_copy_calls++;
            profile_single_owner_async_copy_bytes += copy_bytes;
            profile_single_owner_async_copy_enqueue_us += std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - enqueue_start).count();
        }
        return true;
    };

    // If a split-K MUL_MAT has all of K on one backend, the other backend has
    // no partial contribution. Replicate the owner's complete F32 result with
    // a byte-preserving copy instead of running zero-fill + two ADD graphs in
    // the generic AllReduce. This preserves the CPU-only result bits and keeps
    // the value bit-identical on the inactive backend. The same is valid for
    // expert-sharded MUL_MAT_ID when one backend owns every expert: that owner
    // has already produced every route slot, and the empty shard contributes
    // only zeros. Do not run a numeric reduction for that case.
    auto allreduce_single_owner_copy = [&](size_t i) -> bool {
        const char * enabled = std::getenv("GGML_META_SINGLE_OWNER_COPY");
        const char * mmid_enabled = std::getenv("GGML_META_SINGLE_OWNER_MMID_COPY");
        const bool allow_mul_mat = enabled != nullptr && std::strcmp(enabled, "1") == 0;
        const bool allow_mmid = mmid_enabled != nullptr && std::strcmp(mmid_enabled, "1") == 0;
        if ((!allow_mul_mat && !allow_mmid) || n_backends != 2) {
            return false;
        }

        size_t cpu_index = n_backends;
        size_t gpu_index = n_backends;
        for (size_t j = 0; j < n_backends; ++j) {
            const auto type = ggml_backend_dev_type(
                    ggml_backend_get_device(backend_ctx->backend_configs[j].backend));
            if (type == GGML_BACKEND_DEVICE_TYPE_CPU) cpu_index = j;
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU) gpu_index = j;
        }
        if (cpu_index >= n_backends || gpu_index >= n_backends) {
            return false;
        }

        auto & cpu_config = backend_ctx->backend_configs[cpu_index];
        auto & gpu_config = backend_ctx->backend_configs[gpu_index];
        ggml_cgraph * cpu_graph = cpu_config.cgraphs[i].cgraph_main;
        ggml_cgraph * gpu_graph = gpu_config.cgraphs[i].cgraph_main;
        if (cpu_graph->n_nodes <= 0 || gpu_graph->n_nodes <= 0 ||
                cpu_config.cgraphs[i].offset != gpu_config.cgraphs[i].offset ||
                cpu_graph->n_nodes != gpu_graph->n_nodes) {
            return false;
        }
        ggml_tensor * cpu_tensor = cpu_graph->nodes[cpu_graph->n_nodes - 1];
        ggml_tensor * gpu_tensor = gpu_graph->nodes[gpu_graph->n_nodes - 1];

        if (allow_mmid && cpu_tensor->op == GGML_OP_MUL_MAT_ID && gpu_tensor->op == GGML_OP_MUL_MAT_ID &&
                (cpu_tensor->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                !(gpu_tensor->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                cpu_tensor->type == GGML_TYPE_F32 && gpu_tensor->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(cpu_tensor, gpu_tensor) && ggml_are_same_layout(cpu_tensor, gpu_tensor) &&
                ggml_is_contiguous(cpu_tensor) && ggml_is_contiguous(gpu_tensor) &&
                cpu_tensor->buffer != nullptr && gpu_tensor->buffer != nullptr &&
                cpu_tensor->data != nullptr && gpu_tensor->data != nullptr &&
                ggml_nbytes(cpu_tensor) != 0 && ggml_nbytes(cpu_tensor) == ggml_nbytes(gpu_tensor)) {
            const size_t original_index = cpu_config.cgraphs[i].offset + size_t(cpu_graph->n_nodes - 1);
            if (original_index >= size_t(cgraph->n_nodes)) {
                return false;
            }
            const ggml_tensor * original = cgraph->nodes[original_index];
            if (original->op != GGML_OP_MUL_MAT_ID || original->src[0] == nullptr ||
                    original->src[0]->ne[2] <= 0) {
                return false;
            }

            const ggml_backend_meta_split_state weights_state =
                    ggml_backend_meta_get_split_state(original->src[0], false);
            if (weights_state.axis != GGML_BACKEND_SPLIT_AXIS_2 || weights_state.n_segments != 1 ||
                    weights_state.nr[0] != 1 ||
                    weights_state.ne[cpu_index] != original->src[0]->ne[2] || weights_state.ne[gpu_index] != 0) {
                return false;
            }

            // The CPU result contains all selected expert rows. Copy it as-is;
            // this removes the zero-fill and two ADD stages while preserving
            // the exact F32 bits consumed by the following ADD_ID.
            const bool async_copy = single_owner_copy_async(gpu_config.backend, cpu_tensor, gpu_tensor);
            if (!async_copy) {
                ggml_backend_tensor_copy_async(cpu_config.backend, gpu_config.backend, cpu_tensor, gpu_tensor);
            }
            if (profile_meta) {
                profile_single_owner_copy_calls++;
                profile_single_owner_copy_bytes += ggml_nbytes(cpu_tensor);
            }
            const char * trace = std::getenv("GGML_META_SINGLE_OWNER_MMID_COPY_TRACE");
            if (trace != nullptr && trace[0] != '\0' && trace[0] != '0') {
                std::fprintf(stderr,
                        "[ggml-meta] single-owner-mmid-copy subgraph=%zu tensor=%s owner=CPU inactive=CUDA experts=%lld bytes=%zu transfer=%s\n",
                        i, original->src[0]->name, (long long) original->src[0]->ne[2],
                        ggml_nbytes(cpu_tensor), async_copy ? "async" : "sync");
            }
            return true;
        }

        if (!allow_mul_mat) {
            return false;
        }
        const char * trace = std::getenv("GGML_META_SINGLE_OWNER_COPY_TRACE");
        const bool trace_single_owner = trace != nullptr && trace[0] != '\0' && trace[0] != '0';
        if (trace_single_owner) {
            std::fprintf(stderr,
                    "[ggml-meta] single-owner-probe subgraph=%zu cpu_op=%s cpu_compute=%d gpu_op=%s gpu_compute=%d shape=[%lld,%lld,%lld,%lld]\n",
                    i, ggml_op_name(cpu_tensor->op), int((cpu_tensor->flags & GGML_TENSOR_FLAG_COMPUTE) != 0),
                    ggml_op_name(gpu_tensor->op), int((gpu_tensor->flags & GGML_TENSOR_FLAG_COMPUTE) != 0),
                    (long long) cpu_tensor->ne[0], (long long) cpu_tensor->ne[1],
                    (long long) cpu_tensor->ne[2], (long long) cpu_tensor->ne[3]);
        }
        if (cpu_tensor->op != GGML_OP_MUL_MAT || gpu_tensor->op != GGML_OP_MUL_MAT ||
                !(cpu_tensor->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                (gpu_tensor->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                cpu_tensor->type != GGML_TYPE_F32 || gpu_tensor->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(cpu_tensor, gpu_tensor) ||
                !ggml_are_same_layout(cpu_tensor, gpu_tensor) ||
                !ggml_is_contiguous(cpu_tensor) || !ggml_is_contiguous(gpu_tensor) ||
                cpu_tensor->buffer == nullptr || gpu_tensor->buffer == nullptr ||
                cpu_tensor->data == nullptr || gpu_tensor->data == nullptr ||
                ggml_nbytes(cpu_tensor) == 0 || ggml_nbytes(cpu_tensor) != ggml_nbytes(gpu_tensor)) {
            return false;
        }

        const size_t original_index = cpu_config.cgraphs[i].offset + size_t(cpu_graph->n_nodes - 1);
        if (original_index >= size_t(cgraph->n_nodes)) {
            return false;
        }
        const ggml_tensor * original = cgraph->nodes[original_index];
        if (original->op != GGML_OP_MUL_MAT || original->src[0] == nullptr || original->src[1] == nullptr) {
            return false;
        }
        const ggml_backend_meta_split_state weights_state =
                ggml_backend_meta_get_split_state(original->src[0], false);
        const ggml_backend_meta_split_state input_state =
                ggml_backend_meta_get_split_state(original->src[1], false);
        if (trace_single_owner) {
            std::fprintf(stderr,
                    "[ggml-meta] single-owner-probe-detail subgraph=%zu node=%s weight=%s w_axis=%d w_segments=%u w_cpu=%lld w_gpu=%lld full_k=%lld input_axis=%d input_cpu=%lld input_gpu=%lld\n",
                    i, original->name, original->src[0]->name, int(weights_state.axis), weights_state.n_segments,
                    (long long) weights_state.ne[cpu_index], (long long) weights_state.ne[gpu_index],
                    (long long) original->src[0]->ne[0], int(input_state.axis),
                    (long long) input_state.ne[cpu_index], (long long) input_state.ne[gpu_index]);
        }
        const bool input_on_cpu_only = input_state.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                input_state.n_segments == 1 && input_state.nr[0] == 1 &&
                input_state.ne[cpu_index] == original->src[1]->ne[0] && input_state.ne[gpu_index] == 0;
        if (weights_state.axis != GGML_BACKEND_SPLIT_AXIS_0 || weights_state.n_segments != 1 ||
                weights_state.nr[0] != 1 ||
                (input_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED && !input_on_cpu_only) ||
                weights_state.ne[cpu_index] != original->src[0]->ne[0] ||
                weights_state.ne[gpu_index] != 0) {
            return false;
        }

        const bool async_copy = single_owner_copy_async(gpu_config.backend, cpu_tensor, gpu_tensor);
        if (!async_copy) {
            ggml_backend_tensor_copy_async(cpu_config.backend, gpu_config.backend, cpu_tensor, gpu_tensor);
        }
        if (profile_meta) {
            profile_single_owner_copy_calls++;
            profile_single_owner_copy_bytes += ggml_nbytes(cpu_tensor);
        }
        if (trace_single_owner) {
            std::fprintf(stderr,
                    "[ggml-meta] single-owner-copy subgraph=%zu tensor=%s op=MUL_MAT owner=CPU inactive=CUDA axis=K bytes=%zu transfer=%s\n",
                    i, original->src[0]->name, ggml_nbytes(cpu_tensor), async_copy ? "async" : "sync");
        }
        return true;
    };

    struct hybrid_moe_route_plan {
        ggml_tensor * cpu_tensor = nullptr;
        ggml_tensor * gpu_tensor = nullptr;
        const int32_t * ids = nullptr;
        size_t row_bytes = 0;
        size_t total_bytes = 0;
        size_t transfer_offset_bytes = 0;
        bool defer_gpu_replica = false;
        bool full_output_copy = false;
        bool coalesce_cpu_routes_h2d = false;
        std::vector<size_t> cpu_slots;
        std::vector<size_t> gpu_slots;
    };

    // Expert-sharded MUL_MAT_ID produces disjoint [N, top_k, tokens] slots.
    // A byte gather at this exact graph boundary preserves the operation
    // contract and its following ADD_ID order; it does not move a reduction
    // through a nonlinear op or alter either indexed-exec kernel.
    auto prepare_hybrid_moe_route_plan = [&](size_t i, hybrid_moe_route_plan * plan) -> bool {
        const char * expert_split_env = std::getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
        if (expert_split_env == nullptr || std::strcmp(expert_split_env, "1") != 0 ||
                n_backends != 2 || backend_ctx->comm_ctx != nullptr) {
            return false;
        }

        size_t cpu_index = n_backends;
        size_t gpu_index = n_backends;
        for (size_t j = 0; j < n_backends; ++j) {
            const enum ggml_backend_dev_type type =
                    ggml_backend_dev_type(ggml_backend_get_device(backend_ctx->backend_configs[j].backend));
            if (type == GGML_BACKEND_DEVICE_TYPE_CPU) cpu_index = j;
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU) gpu_index = j;
        }
        if (cpu_index >= n_backends || gpu_index >= n_backends) {
            return false;
        }

        ggml_cgraph * cpu_graph = backend_ctx->backend_configs[cpu_index].cgraphs[i].cgraph_main;
        ggml_cgraph * gpu_graph = backend_ctx->backend_configs[gpu_index].cgraphs[i].cgraph_main;
        if (cpu_graph->n_nodes <= 0 || gpu_graph->n_nodes <= 0) {
            return false;
        }
        ggml_tensor * cpu_tensor = cpu_graph->nodes[cpu_graph->n_nodes - 1];
        ggml_tensor * gpu_tensor = gpu_graph->nodes[gpu_graph->n_nodes - 1];
        if (cpu_tensor->op != GGML_OP_MUL_MAT_ID || gpu_tensor->op != GGML_OP_MUL_MAT_ID ||
                cpu_tensor->src[0] == nullptr || gpu_tensor->src[0] == nullptr ||
                cpu_tensor->src[2] == nullptr || gpu_tensor->src[2] == nullptr ||
                std::strcmp(cpu_tensor->src[0]->name, gpu_tensor->src[0]->name) != 0 ||
                cpu_tensor->type != GGML_TYPE_F32 || gpu_tensor->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(cpu_tensor, gpu_tensor) ||
                !ggml_are_same_layout(cpu_tensor, gpu_tensor) ||
                !ggml_is_contiguous(cpu_tensor) || !ggml_is_contiguous(gpu_tensor) ||
                cpu_tensor->ne[3] != 1 || cpu_tensor->ne[0] <= 0 || cpu_tensor->ne[1] <= 0 ||
                cpu_tensor->ne[2] <= 0 || cpu_tensor->data == nullptr || gpu_tensor->data == nullptr ||
                cpu_tensor->buffer == nullptr || gpu_tensor->buffer == nullptr ||
                !ggml_backend_buffer_is_host(cpu_tensor->buffer)) {
            return false;
        }

        ggml_tensor * cpu_weights = cpu_tensor->src[0];
        ggml_tensor * gpu_weights = gpu_tensor->src[0];
        ggml_tensor * cpu_ids = cpu_tensor->src[2];
        if (cpu_weights->ne[0] != gpu_weights->ne[0] || cpu_weights->ne[1] != gpu_weights->ne[1] ||
                cpu_weights->ne[3] != 1 || gpu_weights->ne[3] != 1 ||
                cpu_weights->ne[1] != cpu_tensor->ne[0] ||
                cpu_ids->type != GGML_TYPE_I32 || gpu_tensor->src[2]->type != GGML_TYPE_I32 ||
                !ggml_are_same_shape(cpu_ids, gpu_tensor->src[2]) ||
                !ggml_is_contiguous(cpu_ids) || cpu_ids->data == nullptr || cpu_ids->buffer == nullptr ||
                !ggml_backend_buffer_is_host(cpu_ids->buffer) ||
                cpu_ids->ne[0] != cpu_tensor->ne[1] || cpu_ids->ne[1] != cpu_tensor->ne[2] ||
                cpu_ids->ne[2] != 1 || cpu_ids->ne[3] != 1) {
            return false;
        }

        const int32_t cpu_base = ggml_get_op_params_i32(cpu_weights, 0);
        const int32_t gpu_base = ggml_get_op_params_i32(gpu_weights, 0);
        const int64_t cpu_count = cpu_weights->ne[2];
        const int64_t gpu_count = gpu_weights->ne[2];
        int64_t full_experts = 0;
        for (int node_index = 0; node_index < cgraph->n_nodes; ++node_index) {
            const ggml_tensor * node = cgraph->nodes[node_index];
            if (node->op == GGML_OP_MUL_MAT_ID && node->src[0] != nullptr &&
                    std::strcmp(node->src[0]->name, cpu_weights->name) == 0) {
                full_experts = node->src[0]->ne[2];
                break;
            }
        }
        const bool cpu_then_gpu = cpu_base == 0 && cpu_count > 0 &&
                gpu_base == cpu_count && gpu_count > 0;
        const bool gpu_then_cpu = gpu_base == 0 && gpu_count > 0 &&
                cpu_base == gpu_count && cpu_count > 0;
        if (full_experts <= 0 || cpu_count + gpu_count != full_experts ||
                (!cpu_then_gpu && !gpu_then_cpu)) {
            return false;
        }

        const size_t row_bytes = size_t(cpu_tensor->ne[0]) * sizeof(float);
        const size_t total_bytes = ggml_nbytes(cpu_tensor);
        if (cpu_tensor->nb[0] != sizeof(float) || cpu_tensor->nb[1] != row_bytes ||
                cpu_tensor->nb[2] != row_bytes * size_t(cpu_tensor->ne[1]) ||
                total_bytes != row_bytes * size_t(cpu_tensor->ne[1]) * size_t(cpu_tensor->ne[2]) ||
                ggml_nbytes(cpu_tensor) != ggml_nbytes(gpu_tensor)) {
            return false;
        }

        plan->cpu_tensor = cpu_tensor;
        plan->gpu_tensor = gpu_tensor;
        plan->ids = static_cast<const int32_t *>(cpu_ids->data);
        plan->row_bytes = row_bytes;
        plan->total_bytes = total_bytes;
        const char * full_copy_env = std::getenv("GGML_META_MOE_ROUTE_GATHER_FULL_COPY");
        plan->full_output_copy = full_copy_env != nullptr && std::strcmp(full_copy_env, "1") == 0;
        const char * coalesce_h2d_env = std::getenv("GGML_META_MOE_ROUTE_GATHER_COALESCE_H2D");
        plan->coalesce_cpu_routes_h2d = coalesce_h2d_env != nullptr && std::strcmp(coalesce_h2d_env, "1") == 0;
        const char * weight_name = cpu_weights->name;
        plan->defer_gpu_replica = std::strstr(weight_name, ".ffn_gate_exps.weight") != nullptr ||
                std::strstr(weight_name, ".ffn_up_exps.weight") != nullptr ||
                std::strstr(weight_name, ".ffn_gate_up_exps.weight") != nullptr;
        plan->cpu_slots.clear();
        plan->gpu_slots.clear();
        const int64_t top_k = cpu_tensor->ne[1];
        const int64_t tokens = cpu_tensor->ne[2];
        for (int64_t token = 0; token < tokens; ++token) {
            for (int64_t slot = 0; slot < top_k; ++slot) {
                const size_t route_index = size_t(slot + top_k * token);
                const int32_t expert = plan->ids[route_index];
                if (expert < 0) {
                    continue;
                }
                if (expert >= full_experts) {
                    return false;
                }
                const bool cpu_owns = expert >= cpu_base && expert < cpu_base + cpu_count;
                const bool gpu_owns = expert >= gpu_base && expert < gpu_base + gpu_count;
                if (cpu_owns == gpu_owns) {
                    return false;
                }
                (gpu_owns ? plan->gpu_slots : plan->cpu_slots).push_back(route_index);
            }
        }

        return true;
    };

    auto ensure_hybrid_reduce_buffer = [&](size_t n_floats, ggml_backend_t gpu_backend) {
        if (backend_ctx->hybrid_reduce_buffer.size() < n_floats) {
            if (backend_ctx->hybrid_reduce_buffer_pinned && backend_ctx->hybrid_reduce_buffer_unregister != nullptr) {
                backend_ctx->hybrid_reduce_buffer_unregister(backend_ctx->hybrid_reduce_buffer.data());
                backend_ctx->hybrid_reduce_buffer_pinned = false;
                backend_ctx->hybrid_reduce_buffer_unregister = nullptr;
            }
            backend_ctx->hybrid_reduce_buffer.resize(n_floats);
        }
        if (!backend_ctx->hybrid_reduce_buffer_pinned &&
                std::getenv("GGML_META_HYBRID_HOST_REDUCE_PINNED") != nullptr) {
            ggml_backend_reg_t gpu_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(gpu_backend));
            using register_host_buffer_rw_t = bool (*)(void *, size_t);
            using unregister_host_buffer_rw_t = void (*)(void *);
            auto register_rw = reinterpret_cast<register_host_buffer_rw_t>(
                ggml_backend_reg_get_proc_address(gpu_reg, "ggml_backend_register_host_buffer_rw"));
            auto unregister_rw = reinterpret_cast<unregister_host_buffer_rw_t>(
                ggml_backend_reg_get_proc_address(gpu_reg, "ggml_backend_unregister_host_buffer_rw"));
            if (register_rw != nullptr && unregister_rw != nullptr &&
                    register_rw(backend_ctx->hybrid_reduce_buffer.data(),
                                backend_ctx->hybrid_reduce_buffer.size() * sizeof(float))) {
                backend_ctx->hybrid_reduce_buffer_pinned = true;
                backend_ctx->hybrid_reduce_buffer_unregister = unregister_rw;
            }
        }
    };

    auto reserve_hybrid_moe_route_batch = [&](std::vector<hybrid_moe_route_plan> * plans) -> bool {
        if (plans == nullptr || plans->empty()) {
            return false;
        }
        ggml_backend_t gpu_backend = nullptr;
        for (size_t j = 0; j < n_backends; ++j) {
            if (ggml_backend_dev_type(ggml_backend_get_device(backend_ctx->backend_configs[j].backend)) ==
                    GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpu_backend = backend_ctx->backend_configs[j].backend;
                break;
            }
        }
        if (gpu_backend == nullptr) {
            return false;
        }
        size_t transfer_bytes = 0;
        size_t required_bytes = 0;
        for (auto & plan : *plans) {
            plan.transfer_offset_bytes = transfer_bytes;
            const size_t plan_transfer_bytes = std::max(
                    plan.full_output_copy ? plan.total_bytes : plan.gpu_slots.size() * plan.row_bytes,
                    plan.coalesce_cpu_routes_h2d ? plan.total_bytes : size_t(0));
            if (plan_transfer_bytes > SIZE_MAX - transfer_bytes) {
                return false;
            }
            transfer_bytes += plan_transfer_bytes;
            required_bytes = std::max(required_bytes, plan.total_bytes);
        }
        required_bytes = std::max(required_bytes, transfer_bytes);
        if (required_bytes != 0) {
            // Keep the host allocation stable from enqueue through verification:
            // a later vector resize would invalidate destinations for pending
            // async D2H copies belonging to another projection in the batch.
            ensure_hybrid_reduce_buffer((required_bytes + sizeof(float) - 1) / sizeof(float), gpu_backend);
        }
        return true;
    };

    auto prefetch_hybrid_moe_routes = [&](const hybrid_moe_route_plan & plan) -> bool {
        if (plan.gpu_slots.empty()) {
            return true;
        }
        ggml_backend_t gpu_backend = nullptr;
        for (size_t j = 0; j < n_backends; ++j) {
            if (ggml_backend_dev_type(ggml_backend_get_device(backend_ctx->backend_configs[j].backend)) ==
                    GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpu_backend = backend_ctx->backend_configs[j].backend;
                break;
            }
        }
        if (gpu_backend == nullptr) {
            return false;
        }
        auto * transfer = reinterpret_cast<uint8_t *>(backend_ctx->hybrid_reduce_buffer.data());
        if (plan.full_output_copy) {
            ggml_backend_tensor_get_async(gpu_backend, plan.gpu_tensor,
                    transfer + plan.transfer_offset_bytes, 0, plan.total_bytes);
            return true;
        }
        for (size_t route = 0; route < plan.gpu_slots.size(); ++route) {
            const size_t source_offset = plan.gpu_slots[route] * plan.row_bytes;
            const size_t transfer_offset = plan.transfer_offset_bytes + route * plan.row_bytes;
            ggml_backend_tensor_get_async(gpu_backend, plan.gpu_tensor,
                    transfer + transfer_offset, source_offset, plan.row_bytes);
        }
        return true;
    };

    std::vector<uint8_t> hybrid_moe_route_verify_buffer;
    auto allreduce_hybrid_moe_routes = [&](size_t i, const hybrid_moe_route_plan & plan,
            bool gpu_routes_prefetched, bool gpu_already_synchronized) -> bool {
        const auto gather_start = profile_meta ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        ggml_backend_t gpu_backend = nullptr;
        for (size_t j = 0; j < n_backends; ++j) {
            if (ggml_backend_dev_type(ggml_backend_get_device(backend_ctx->backend_configs[j].backend)) ==
                    GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpu_backend = backend_ctx->backend_configs[j].backend;
                break;
            }
        }
        if (gpu_backend == nullptr) {
            return false;
        }

        if (!gpu_routes_prefetched && !plan.gpu_slots.empty()) {
            auto * transfer = reinterpret_cast<uint8_t *>(backend_ctx->hybrid_reduce_buffer.data());
            if (plan.full_output_copy) {
                ggml_backend_tensor_get_async(gpu_backend, plan.gpu_tensor,
                        transfer + plan.transfer_offset_bytes, 0, plan.total_bytes);
            } else {
                for (size_t route = 0; route < plan.gpu_slots.size(); ++route) {
                    const size_t source_offset = plan.gpu_slots[route] * plan.row_bytes;
                    const size_t transfer_offset = plan.transfer_offset_bytes + route * plan.row_bytes;
                    ggml_backend_tensor_get_async(gpu_backend, plan.gpu_tensor,
                            transfer + transfer_offset, source_offset, plan.row_bytes);
                }
            }
        }

        // The CPU kernel leaves foreign route slots at +0. The CUDA pair-v6
        // kernel does the same. Copy each owning slot verbatim and preserve the
        // original immediate boundary before ADD_ID (which retains top-k order).
        if (!plan.gpu_slots.empty()) {
            if (!gpu_already_synchronized) {
                ggml_backend_synchronize(gpu_backend);
            }
            const auto * transfer = reinterpret_cast<const uint8_t *>(backend_ctx->hybrid_reduce_buffer.data());
            auto * cpu_output = static_cast<uint8_t *>(plan.cpu_tensor->data);
            for (size_t route = 0; route < plan.gpu_slots.size(); ++route) {
                const size_t output_offset = plan.gpu_slots[route] * plan.row_bytes;
                const size_t transfer_offset = plan.transfer_offset_bytes +
                        (plan.full_output_copy ? output_offset : route * plan.row_bytes);
                std::memcpy(cpu_output + output_offset, transfer + transfer_offset, plan.row_bytes);
            }
        }

        // For gate/up projections, the next operation is per-route activation.
        // The CPU computes it from the fully gathered slots; the CUDA branch
        // may keep its local slots. The existing mirrored-input boundary before
        // the down projection copies the CPU activation to CUDA. Other MMIDs
        // still need both replicas complete before the original ADD_ID order.
        const auto * cpu_output = static_cast<const uint8_t *>(plan.cpu_tensor->data);
        if (!plan.defer_gpu_replica && !plan.cpu_slots.empty()) {
            if (plan.coalesce_cpu_routes_h2d) {
                auto * transfer = reinterpret_cast<uint8_t *>(backend_ctx->hybrid_reduce_buffer.data());
                uint8_t * stage = transfer + plan.transfer_offset_bytes;
                std::memcpy(stage, cpu_output, plan.total_bytes);
                ggml_backend_tensor_set_async(gpu_backend, plan.gpu_tensor,
                        stage, 0, plan.total_bytes);
            } else {
                for (const size_t route_index : plan.cpu_slots) {
                    const size_t offset = route_index * plan.row_bytes;
                    ggml_backend_tensor_set_async(gpu_backend, plan.gpu_tensor,
                            cpu_output + offset, offset, plan.row_bytes);
                }
            }
        }

        const char * verify_env = std::getenv("GGML_META_MOE_ROUTE_GATHER_VERIFY");
        if (verify_env != nullptr && std::strcmp(verify_env, "1") == 0) {
            if (hybrid_moe_route_verify_buffer.size() < plan.total_bytes) {
                hybrid_moe_route_verify_buffer.resize(plan.total_bytes);
            }
            ggml_backend_synchronize(gpu_backend);
            ggml_backend_tensor_get_async(gpu_backend, plan.gpu_tensor,
                    hybrid_moe_route_verify_buffer.data(), 0, plan.total_bytes);
            ggml_backend_synchronize(gpu_backend);
            const auto * gpu_output = hybrid_moe_route_verify_buffer.data();
            if (plan.defer_gpu_replica) {
                std::vector<bool> gpu_owned(plan.cpu_tensor->ne[1] * plan.cpu_tensor->ne[2], false);
                for (size_t gpu_route = 0; gpu_route < plan.gpu_slots.size(); ++gpu_route) {
                    const size_t route_index = plan.gpu_slots[gpu_route];
                    gpu_owned[route_index] = true;
                    const size_t offset = route_index * plan.row_bytes;
                    if (std::memcmp(static_cast<const uint8_t *>(plan.cpu_tensor->data) + offset,
                                gpu_output + offset, plan.row_bytes) != 0) {
                        GGML_ABORT("MUL_MAT_ID deferred route byte mismatch at graph node %zu", i);
                    }
                }
                for (size_t route_index = 0; route_index < gpu_owned.size(); ++route_index) {
                    if (gpu_owned[route_index]) continue;
                    const size_t offset = route_index * plan.row_bytes;
                    for (size_t byte = 0; byte < plan.row_bytes; ++byte) {
                        if (gpu_output[offset + byte] != 0) {
                            GGML_ABORT("MUL_MAT_ID non-owner CUDA route is nonzero at graph node %zu", i);
                        }
                    }
                }
            } else if (std::memcmp(plan.cpu_tensor->data, gpu_output, plan.total_bytes) != 0) {
                GGML_ABORT("MUL_MAT_ID route-gather byte mismatch at graph node %zu", i);
            }
        }

        const size_t d2h_bytes = plan.gpu_slots.empty() ? 0 :
                (plan.full_output_copy ? plan.total_bytes : plan.gpu_slots.size() * plan.row_bytes);
        const size_t h2d_bytes = plan.defer_gpu_replica ? 0 :
                (plan.coalesce_cpu_routes_h2d ? plan.total_bytes : plan.cpu_slots.size() * plan.row_bytes);
        const size_t h2d_calls = plan.defer_gpu_replica || plan.cpu_slots.empty() ? 0 :
                (plan.coalesce_cpu_routes_h2d ? 1 : plan.cpu_slots.size());
        const size_t transferred_bytes = d2h_bytes + h2d_bytes;
        const char * trace_env = std::getenv("GGML_META_MOE_ROUTE_GATHER_TRACE");
        if (trace_env != nullptr && std::strcmp(trace_env, "1") == 0) {
            std::fprintf(stderr,
                    "[ggml-meta] MUL_MAT_ID route-gather tensor=%s cpu_routes=%zu cuda_routes=%zu inactive_routes=%lld copied_bytes=%zu d2h_bytes=%zu h2d_bytes=%zu h2d_calls=%zu copy_mode=%s h2d_mode=%s output_bytes=%zu cuda_replica=%s verify=%d\n",
                    plan.cpu_tensor->src[0]->name, plan.cpu_slots.size(), plan.gpu_slots.size(),
                    (long long) (plan.cpu_tensor->ne[1] * plan.cpu_tensor->ne[2]) -
                            (long long) (plan.cpu_slots.size() + plan.gpu_slots.size()),
                    transferred_bytes, d2h_bytes, h2d_bytes, h2d_calls,
                    plan.full_output_copy ? "full-output" : "selected-routes",
                    plan.coalesce_cpu_routes_h2d ? "full-output" : "selected-routes", plan.total_bytes,
                    plan.defer_gpu_replica ? "partial" : "full",
                    verify_env != nullptr && std::strcmp(verify_env, "1") == 0);
        }
        if (profile_meta) {
            profile_moe_route_gather_us += std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - gather_start).count();
            profile_moe_route_gather_calls++;
            profile_moe_route_gather_bytes += transferred_bytes;
        }
        return true;
    };

    auto prefetch_hybrid_moe_route_batch = [&](const std::vector<hybrid_moe_route_plan> & plans) -> bool {
        for (const auto & plan : plans) {
            if (!prefetch_hybrid_moe_routes(plan)) {
                return false;
            }
        }
        return true;
    };

    auto allreduce_hybrid_moe_route_batch = [&](size_t i,
            const std::vector<hybrid_moe_route_plan> & plans, bool gpu_routes_prefetched) -> bool {
        if (plans.empty()) {
            return false;
        }
        if (!gpu_routes_prefetched && !prefetch_hybrid_moe_route_batch(plans)) {
            return false;
        }
        ggml_backend_t gpu_backend = nullptr;
        bool has_gpu_routes = false;
        for (size_t j = 0; j < n_backends; ++j) {
            if (ggml_backend_dev_type(ggml_backend_get_device(backend_ctx->backend_configs[j].backend)) ==
                    GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpu_backend = backend_ctx->backend_configs[j].backend;
                break;
            }
        }
        if (gpu_backend == nullptr) {
            return false;
        }
        for (const auto & plan : plans) {
            has_gpu_routes = has_gpu_routes || !plan.gpu_slots.empty();
        }
        if (has_gpu_routes) {
            // Both independent projections have completed on the same CUDA
            // stream. Wait once, then gather each owner's rows verbatim.
            ggml_backend_synchronize(gpu_backend);
        }
        for (const auto & plan : plans) {
            if (!allreduce_hybrid_moe_routes(i, plan, /*gpu_routes_prefetched =*/ true,
                        /*gpu_already_synchronized =*/ has_gpu_routes)) {
                return false;
            }
        }
        const char * trace_env = std::getenv("GGML_META_MOE_ROUTE_GATHER_TRACE");
        if (trace_env != nullptr && std::strcmp(trace_env, "1") == 0) {
            size_t d2h_bytes = 0;
            size_t h2d_bytes = 0;
            size_t h2d_calls = 0;
            for (const auto & plan : plans) {
                d2h_bytes += plan.gpu_slots.empty() ? 0 :
                        (plan.full_output_copy ? plan.total_bytes : plan.gpu_slots.size() * plan.row_bytes);
                h2d_bytes += plan.defer_gpu_replica ? 0 :
                        (plan.coalesce_cpu_routes_h2d ? plan.total_bytes : plan.cpu_slots.size() * plan.row_bytes);
                h2d_calls += plan.defer_gpu_replica || plan.cpu_slots.empty() ? 0 :
                        (plan.coalesce_cpu_routes_h2d ? 1 : plan.cpu_slots.size());
            }
            std::fprintf(stderr,
                    "[ggml-meta] MUL_MAT_ID route-gather-batch subgraph=%zu tensors=%zu gpu_syncs=%d copied_bytes=%zu d2h_bytes=%zu h2d_bytes=%zu h2d_calls=%zu copy_mode=%s h2d_mode=%s\n",
                    i, plans.size(), has_gpu_routes ? 1 : 0, d2h_bytes + h2d_bytes,
                    d2h_bytes, h2d_bytes, h2d_calls,
                    plans.front().full_output_copy ? "full-output" : "selected-routes",
                    plans.front().coalesce_cpu_routes_h2d ? "full-output" : "selected-routes");
        }
        return true;
    };

    auto moe_projection = [](const char * name) -> std::pair<int, std::string> {
        if (name == nullptr) {
            return {0, {}};
        }
        const std::string value(name);
        constexpr const char * gate_suffix = ".ffn_gate_exps.weight";
        constexpr const char * up_suffix = ".ffn_up_exps.weight";
        const size_t gate_len = std::strlen(gate_suffix);
        const size_t up_len = std::strlen(up_suffix);
        if (value.size() > gate_len && value.compare(value.size() - gate_len, gate_len, gate_suffix) == 0) {
            return {1, value.substr(0, value.size() - gate_len)};
        }
        if (value.size() > up_len && value.compare(value.size() - up_len, up_len, up_suffix) == 0) {
            return {2, value.substr(0, value.size() - up_len)};
        }
        return {0, {}};
    };

    auto hybrid_moe_gate_up_pair = [&](size_t i,
            const hybrid_moe_route_plan & gate_plan,
            const hybrid_moe_route_plan & up_plan) -> bool {
        const char * batch_env = std::getenv("GGML_META_MOE_ROUTE_GATHER_BATCH");
        if (batch_env == nullptr || std::strcmp(batch_env, "1") != 0 ||
                i + 1 >= backend_ctx->n_subgraphs ||
                !backend_ctx->subgraph_allreduce[i] || !backend_ctx->subgraph_allreduce[i + 1] ||
                !backend_ctx->subgraph_mirror_sync_nodes[i].empty() ||
                !gate_plan.defer_gpu_replica || !up_plan.defer_gpu_replica ||
                gate_plan.cpu_tensor == nullptr || up_plan.cpu_tensor == nullptr ||
                gate_plan.gpu_tensor == nullptr || up_plan.gpu_tensor == nullptr) {
            return false;
        }

        const auto gate_name = moe_projection(gate_plan.cpu_tensor->src[0]->name);
        const auto up_name = moe_projection(up_plan.cpu_tensor->src[0]->name);
        if (gate_name.first != 1 || up_name.first != 2 || gate_name.second != up_name.second ||
                gate_plan.cpu_tensor->src[1] != up_plan.cpu_tensor->src[1] ||
                gate_plan.cpu_tensor->src[2] != up_plan.cpu_tensor->src[2] ||
                gate_plan.gpu_tensor->src[1] != up_plan.gpu_tensor->src[1] ||
                gate_plan.gpu_tensor->src[2] != up_plan.gpu_tensor->src[2] ||
                gate_plan.cpu_tensor->src[0]->type != GGML_TYPE_PQ2_0 ||
                up_plan.cpu_tensor->src[0]->type != GGML_TYPE_PQ2_0 ||
                gate_plan.gpu_tensor->src[0]->type != GGML_TYPE_PQ2_0 ||
                up_plan.gpu_tensor->src[0]->type != GGML_TYPE_PQ2_0) {
            return false;
        }

        const size_t cpu_index = size_t(std::find_if(backend_ctx->backend_configs.begin(),
                backend_ctx->backend_configs.end(), [](const auto & config) {
                    return ggml_backend_dev_type(ggml_backend_get_device(config.backend)) ==
                            GGML_BACKEND_DEVICE_TYPE_CPU;
                }) - backend_ctx->backend_configs.begin());
        const size_t gpu_index = size_t(std::find_if(backend_ctx->backend_configs.begin(),
                backend_ctx->backend_configs.end(), [](const auto & config) {
                    return ggml_backend_dev_type(ggml_backend_get_device(config.backend)) ==
                            GGML_BACKEND_DEVICE_TYPE_GPU;
                }) - backend_ctx->backend_configs.begin());
        if (cpu_index >= n_backends || gpu_index >= n_backends) {
            return false;
        }
        const ggml_cgraph * cpu_graph = backend_ctx->backend_configs[cpu_index].cgraphs[i].cgraph_main;
        const ggml_cgraph * gpu_graph = backend_ctx->backend_configs[gpu_index].cgraphs[i].cgraph_main;
        const ggml_cgraph * cpu_next = backend_ctx->backend_configs[cpu_index].cgraphs[i + 1].cgraph_main;
        const ggml_cgraph * gpu_next = backend_ctx->backend_configs[gpu_index].cgraphs[i + 1].cgraph_main;
        return cpu_graph->n_nodes == 1 && gpu_graph->n_nodes == 1 &&
                cpu_graph->nodes[0] == gate_plan.cpu_tensor && gpu_graph->nodes[0] == gate_plan.gpu_tensor &&
                cpu_next->n_nodes == 1 && gpu_next->n_nodes == 1 &&
                cpu_next->nodes[0] == up_plan.cpu_tensor && gpu_next->nodes[0] == up_plan.gpu_tensor;
    };

    auto prepare_hybrid_reduce = [&](size_t i) -> bool {
        ggml_tensor * cpu_tensor = nullptr;
        ggml_tensor * gpu_tensor = nullptr;
        const char * prefetch_enabled = std::getenv("GGML_META_HYBRID_HOST_REDUCE_PREFETCH");
        if (prefetch_enabled == nullptr || prefetch_enabled[0] == '0' || backend_ctx->comm_ctx != nullptr ||
                !get_hybrid_reduce_tensors(i, &cpu_tensor, &gpu_tensor)) {
            return false;
        }
        const size_t n_floats = size_t(ggml_nelements(gpu_tensor));
        ensure_hybrid_reduce_buffer(n_floats, backend_ctx->backend_configs[1].backend);
        return true;
    };

    auto prefetch_hybrid_reduce = [&](size_t i) -> bool {
        ggml_tensor * cpu_tensor = nullptr;
        ggml_tensor * gpu_tensor = nullptr;
        if (!get_hybrid_reduce_tensors(i, &cpu_tensor, &gpu_tensor)) {
            return false;
        }
        // The copy is ordered after the just-submitted CUDA graph in the same
        // backend stream. The host buffer is not read until the later sync.
        ggml_backend_tensor_get_async(backend_ctx->backend_configs[1].backend,
                gpu_tensor, backend_ctx->hybrid_reduce_buffer.data(), 0, ggml_nbytes(gpu_tensor));
        return true;
    };

    auto allreduce_hybrid_host = [&](size_t i, bool gpu_partial_prefetched) -> bool {
        ggml_tensor * cpu_tensor = nullptr;
        ggml_tensor * gpu_tensor = nullptr;
        if (!get_hybrid_reduce_tensors(i, &cpu_tensor, &gpu_tensor)) {
            return false;
        }

        const size_t n_floats = size_t(ggml_nelements(gpu_tensor));
        ensure_hybrid_reduce_buffer(n_floats, backend_ctx->backend_configs[1].backend);
        const auto hybrid_start = profile_meta ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const auto wait_start = profile_meta ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (!gpu_partial_prefetched) {
            ggml_backend_tensor_get_async(backend_ctx->backend_configs[1].backend, gpu_tensor,
                    backend_ctx->hybrid_reduce_buffer.data(), 0, ggml_nbytes(gpu_tensor));
        }
        ggml_backend_synchronize(backend_ctx->backend_configs[1].backend);
        if (profile_meta) {
            profile_hybrid_wait_us += std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - wait_start).count();
        }

        float * cpu_sum = static_cast<float *>(cpu_tensor->data);
        float * transfer_sum = backend_ctx->hybrid_reduce_buffer.data();
        const size_t reduce_bytes = ggml_nbytes(cpu_tensor);
        for (size_t k = 0; k < n_floats; ++k) {
            cpu_sum[k] = cpu_sum[k] + transfer_sum[k];
        }
        ggml_backend_tensor_set_async(backend_ctx->backend_configs[1].backend,
                gpu_tensor, cpu_sum, 0, reduce_bytes);
        if (std::getenv("GGML_META_HYBRID_HOST_REDUCE_VERIFY") != nullptr) {
            ggml_backend_synchronize(backend_ctx->backend_configs[1].backend);
            ggml_backend_tensor_get_async(backend_ctx->backend_configs[1].backend,
                    gpu_tensor, backend_ctx->hybrid_reduce_buffer.data(), 0, ggml_nbytes(gpu_tensor));
            ggml_backend_synchronize(backend_ctx->backend_configs[1].backend);
            if (std::memcmp(cpu_sum, backend_ctx->hybrid_reduce_buffer.data(), ggml_nbytes(cpu_tensor)) != 0) {
                GGML_ABORT("hybrid CPU/GPU allreduce replica mismatch at graph node %zu", i);
            }
        }
        if (profile_meta) {
            profile_hybrid_reduce_us += std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - hybrid_start).count();
            profile_hybrid_reduce_calls++;
        }
        return true;
    };

    std::vector<hybrid_moe_route_plan> pending_hybrid_moe_route_pair;
    size_t pending_hybrid_moe_route_pair_next = backend_ctx->n_subgraphs;
    bool pending_hybrid_moe_route_pair_prefetched = false;
    std::set<int> synced_expert_route_ids;
    for (size_t i = 0; i < backend_ctx->n_subgraphs; i++) {
        bool hybrid_partial_prefetched = false;
        const char * cpu_first_env = std::getenv("GGML_META_CPU_FIRST");
        const bool cpu_first = cpu_first_env != nullptr && cpu_first_env[0] == '1';
        hybrid_moe_route_plan moe_route_plan;
        std::vector<hybrid_moe_route_plan> paired_moe_route_plans;
        bool starts_moe_route_pair = false;
        const bool completes_moe_route_pair = !pending_hybrid_moe_route_pair.empty();
        bool hybrid_moe_route_ready = false;
        if (completes_moe_route_pair) {
            GGML_ASSERT(i == pending_hybrid_moe_route_pair_next);
            GGML_ASSERT(pending_hybrid_moe_route_pair.size() == 2);
            GGML_ASSERT(pending_hybrid_moe_route_pair_prefetched);
            paired_moe_route_plans = std::move(pending_hybrid_moe_route_pair);
            pending_hybrid_moe_route_pair.clear();
            pending_hybrid_moe_route_pair_next = backend_ctx->n_subgraphs;

            size_t cpu_index = n_backends;
            size_t gpu_index = n_backends;
            for (size_t j = 0; j < n_backends; ++j) {
                const auto type = ggml_backend_dev_type(
                        ggml_backend_get_device(backend_ctx->backend_configs[j].backend));
                if (type == GGML_BACKEND_DEVICE_TYPE_CPU) cpu_index = j;
                if (type == GGML_BACKEND_DEVICE_TYPE_GPU) gpu_index = j;
            }
            GGML_ASSERT(cpu_index < n_backends && gpu_index < n_backends);
            const ggml_cgraph * cpu_graph = backend_ctx->backend_configs[cpu_index].cgraphs[i].cgraph_main;
            const ggml_cgraph * gpu_graph = backend_ctx->backend_configs[gpu_index].cgraphs[i].cgraph_main;
            GGML_ASSERT(cpu_graph->n_nodes > 0 && gpu_graph->n_nodes > 0 &&
                    cpu_graph->nodes[cpu_graph->n_nodes - 1] == paired_moe_route_plans[1].cpu_tensor &&
                    gpu_graph->nodes[gpu_graph->n_nodes - 1] == paired_moe_route_plans[1].gpu_tensor);
        } else if (!cpu_first && i + 1 < backend_ctx->n_subgraphs &&
                backend_ctx->subgraph_allreduce[i] &&
                prepare_hybrid_moe_route_plan(i, &moe_route_plan)) {
            const char * batch_env = std::getenv("GGML_META_MOE_ROUTE_GATHER_BATCH");
            if (batch_env != nullptr && std::strcmp(batch_env, "1") == 0 &&
                    prepare_hybrid_moe_route_plan(i + 1, &paired_moe_route_plans.emplace_back()) &&
                    hybrid_moe_gate_up_pair(i, moe_route_plan, paired_moe_route_plans.back())) {
                paired_moe_route_plans.insert(paired_moe_route_plans.begin(), moe_route_plan);
                GGML_ASSERT(reserve_hybrid_moe_route_batch(&paired_moe_route_plans));
                starts_moe_route_pair = true;
            } else {
                paired_moe_route_plans.clear();
                std::vector<hybrid_moe_route_plan> single_plan{moe_route_plan};
                GGML_ASSERT(reserve_hybrid_moe_route_batch(&single_plan));
                moe_route_plan = std::move(single_plan.front());
                hybrid_moe_route_ready = true;
            }
        }
        bool hybrid_moe_routes_prefetched = false;
        const bool hybrid_prefetch_ready = !hybrid_moe_route_ready && !starts_moe_route_pair &&
                !completes_moe_route_pair && !cpu_first &&
                i + 1 < backend_ctx->n_subgraphs && backend_ctx->subgraph_allreduce[i] &&
                prepare_hybrid_reduce(i);
        const char * moe_device_trace = std::getenv("GGML_META_MOE_DEVICE_TRACE");
        if (moe_device_trace != nullptr && moe_device_trace[0] != '\0' && moe_device_trace[0] != '0') {
            for (size_t j = 0; j < n_backends; ++j) {
                auto & bcj = backend_ctx->backend_configs[j];
                ggml_cgraph * graph = bcj.cgraphs[i].cgraph_main;
                const char * device = ggml_backend_dev_name(ggml_backend_get_device(bcj.backend));
                for (int node_index = 0; node_index < graph->n_nodes; ++node_index) {
                    const ggml_tensor * node = graph->nodes[node_index];
                    if (std::strncmp(node->name, "ffn_moe_", 8) != 0) {
                        continue;
                    }
                    std::fprintf(stderr,
                            "[ggml-meta-moe-device] device=%s compute=%d node=%s op=%s type=%s\n",
                            device, int((node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0),
                            node->name, ggml_op_name(node->op), ggml_type_name(node->type));
                }
            }
        }
        // Default: queue accelerator work before the synchronous CPU backend.
        // GGML_META_CPU_FIRST=1 is a diagnostic A/B switch that changes only
        // submission order; tensor placement and graph partitioning are fixed.
        for (size_t pass = 0; pass < 2; ++pass) {
          for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            const bool is_cpu = ggml_backend_dev_type(ggml_backend_get_device(bcj.backend)) ==
                    GGML_BACKEND_DEVICE_TYPE_CPU;
            const bool submit_cpu = cpu_first ? (pass == 0) : (pass == 1);
            if (is_cpu != submit_cpu) {
                continue;
            }
            const auto compute_start = profile_meta ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, bcj.cgraphs[i].cgraph_main);
            if (profile_meta && is_cpu) {
                profile_cpu_us += std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - compute_start).count();
            }
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            if (!is_cpu) {
                if (hybrid_moe_route_ready) {
                    hybrid_moe_routes_prefetched = prefetch_hybrid_moe_routes(moe_route_plan);
                } else if (completes_moe_route_pair) {
                    hybrid_moe_routes_prefetched = pending_hybrid_moe_route_pair_prefetched &&
                            prefetch_hybrid_moe_routes(paired_moe_route_plans[1]);
                } else if (starts_moe_route_pair) {
                    hybrid_moe_routes_prefetched = prefetch_hybrid_moe_routes(paired_moe_route_plans[0]);
                } else if (hybrid_prefetch_ready) {
                    hybrid_partial_prefetched = prefetch_hybrid_reduce(i);
                }
            }
          }
        }

        if (n_backends > 1 && i < backend_ctx->n_subgraphs - 1 &&
                backend_ctx->subgraph_allreduce[i]) {
            if (starts_moe_route_pair) {
                GGML_ASSERT(pending_hybrid_moe_route_pair.empty());
                GGML_ASSERT(paired_moe_route_plans.size() == 2);
                GGML_ASSERT(hybrid_moe_routes_prefetched);
                pending_hybrid_moe_route_pair = std::move(paired_moe_route_plans);
                pending_hybrid_moe_route_pair_next = i + 1;
                pending_hybrid_moe_route_pair_prefetched = true;
            } else {
            bool backend_allreduce_success = false;
            if (backend_ctx->comm_ctx) {
                std::vector<ggml_tensor *> nodes;
                nodes.reserve(n_backends);
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    ggml_cgraph * cgraph_ij = bcj.cgraphs[i].cgraph_main;
                    nodes.push_back(cgraph_ij->nodes[cgraph_ij->n_nodes-1]);
                }
                backend_allreduce_success = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes.data());
            }

            bool route_gather_success = false;
            if (!backend_allreduce_success && completes_moe_route_pair) {
                route_gather_success = allreduce_hybrid_moe_route_batch(i,
                        paired_moe_route_plans, hybrid_moe_routes_prefetched);
                if (!route_gather_success) {
                    GGML_ABORT("failed exact batched MoE route gather at graph node %zu", i);
                }
                pending_hybrid_moe_route_pair_prefetched = false;
            } else if (!backend_allreduce_success && hybrid_moe_route_ready) {
                route_gather_success = allreduce_hybrid_moe_routes(i, moe_route_plan,
                        hybrid_moe_routes_prefetched, /*gpu_already_synchronized =*/ false);
            }
            if (!backend_allreduce_success && !route_gather_success) {
                if (!allreduce_hybrid_host(i, hybrid_partial_prefetched)) {
                    const auto single_owner_start = profile_meta ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    const bool single_owner_copied = allreduce_single_owner_copy(i);
                    if (profile_meta && single_owner_copied) {
                        profile_single_owner_copy_us += std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - single_owner_start).count();
                    }
                    if (!single_owner_copied) {
                        const auto reduce_start = profile_meta ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                        const ggml_status status = allreduce_fallback(i);
                        if (profile_meta) {
                            profile_reduce_us += std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - reduce_start).count();
                            profile_reduce_calls++;
                        }
                        if (status != GGML_STATUS_SUCCESS) {
                            return status;
                        }
                    }
                }
            }

            const char * mmid_hash_env = std::getenv("GGML_META_MMID_OUTPUT_HASH");
            if (mmid_hash_env != nullptr && mmid_hash_env[0] != '\0' && mmid_hash_env[0] != '0') {
                for (size_t j = 0; j < n_backends; ++j) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    if (ggml_backend_dev_type(ggml_backend_get_device(bcj.backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                        continue;
                    }
                    ggml_cgraph * subgraph = bcj.cgraphs[i].cgraph_main;
                    ggml_tensor * reduced = subgraph->nodes[subgraph->n_nodes - 1];
                    if (reduced->op != GGML_OP_MUL_MAT_ID || reduced->src[0] == nullptr ||
                            reduced->type != GGML_TYPE_F32 || !ggml_is_contiguous(reduced)) {
                        break;
                    }
                    std::vector<uint8_t> bytes(ggml_nbytes(reduced));
                    ggml_backend_tensor_get(reduced, bytes.data(), 0, bytes.size());
                    std::fprintf(stderr,
                            "[ggml-meta] MUL_MAT_ID reduced hash tensor=%s subgraph=%zu bytes=%zu hash=%016llx\n",
                            reduced->src[0]->name, i, bytes.size(),
                            (unsigned long long) ggml_backend_meta_hash_bytes(bytes.data(), bytes.size()));
                    break;
                }
            }
            }
        }

        if (i < backend_ctx->n_subgraphs - 1 &&
                !backend_ctx->subgraph_mirror_sync_nodes[i].empty()) {
            size_t cpu_index = n_backends;
            size_t gpu_index = n_backends;
            for (size_t j = 0; j < n_backends; ++j) {
                const enum ggml_backend_dev_type type =
                        ggml_backend_dev_type(ggml_backend_get_device(backend_ctx->backend_configs[j].backend));
                if (type == GGML_BACKEND_DEVICE_TYPE_CPU) cpu_index = j;
                if (type == GGML_BACKEND_DEVICE_TYPE_GPU) gpu_index = j;
            }
            GGML_ASSERT(cpu_index < n_backends && gpu_index < n_backends);
            auto & cpu_config = backend_ctx->backend_configs[cpu_index];
            auto & gpu_config = backend_ctx->backend_configs[gpu_index];
            if (!expert_input_async_enabled) {
                // Keep the established transfer path byte-for-byte and call-for-call
                // unchanged unless pinned async staging is explicitly requested.
                for (const int source_index : backend_ctx->subgraph_mirror_sync_nodes[i]) {
                    GGML_ASSERT(source_index >= 0 && source_index < cgraph->n_nodes);
                    ggml_tensor * cpu_tensor = cpu_config.nodes[size_t(source_index)];
                    ggml_tensor * gpu_tensor = gpu_config.nodes[size_t(source_index)];
                    GGML_ASSERT(cpu_tensor != nullptr && gpu_tensor != nullptr);
                    GGML_ASSERT(ggml_are_same_layout(cpu_tensor, gpu_tensor));
                    if (cpu_tensor->type == GGML_TYPE_I32 &&
                            !synced_expert_route_ids.insert(source_index).second) {
                        continue;
                    }
                    const auto sync_start = profile_meta ? std::chrono::steady_clock::now()
                                                         : std::chrono::steady_clock::time_point{};
                    ggml_backend_tensor_copy_async(cpu_config.backend, gpu_config.backend,
                            cpu_tensor, gpu_tensor);
                    if (profile_meta) {
                        profile_expert_input_sync_calls++;
                        profile_expert_input_sync_bytes += ggml_nbytes(cpu_tensor);
                        profile_expert_input_sync_us += std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - sync_start).count();
                    }
                    const char * trace = std::getenv("GGML_META_EXPERT_INPUT_SYNC_TRACE");
                    if (trace != nullptr && trace[0] != '\0' && trace[0] != '0') {
                        std::fprintf(stderr, "[ggml-meta] expert input synchronized CPU->CUDA tensor=%s source_node=%d type=%s shape=[%lld,%lld,%lld,%lld] bytes=%zu contiguous=%d\n",
                                cgraph->nodes[source_index]->name, source_index, ggml_type_name(cpu_tensor->type),
                                (long long) cpu_tensor->ne[0], (long long) cpu_tensor->ne[1],
                                (long long) cpu_tensor->ne[2], (long long) cpu_tensor->ne[3],
                                ggml_nbytes(cpu_tensor), ggml_is_contiguous(cpu_tensor));
                    }
                }
            } else {
            std::vector<int> expert_input_sources;
            expert_input_sources.reserve(backend_ctx->subgraph_mirror_sync_nodes[i].size());
            size_t expert_input_stage_bytes = 0;
            bool expert_input_sources_host = true;
            for (const int source_index : backend_ctx->subgraph_mirror_sync_nodes[i]) {
                GGML_ASSERT(source_index >= 0 && source_index < cgraph->n_nodes);
                ggml_tensor * cpu_tensor = cpu_config.nodes[size_t(source_index)];
                ggml_tensor * gpu_tensor = gpu_config.nodes[size_t(source_index)];
                GGML_ASSERT(cpu_tensor != nullptr && gpu_tensor != nullptr);
                // A replicated activation can be a view (for example a sliced
                // SSM/QKV activation).  Its logical shape is insufficient for
                // a raw backend copy: require identical strides, but do not
                // reject a correctly corresponding non-contiguous view.
                GGML_ASSERT(ggml_are_same_layout(cpu_tensor, gpu_tensor));
                if (cpu_tensor->type == GGML_TYPE_I32 &&
                        !synced_expert_route_ids.insert(source_index).second) {
                    continue;
                }
                expert_input_sources.push_back(source_index);
                const size_t copy_bytes = ggml_nbytes(cpu_tensor);
                if (copy_bytes > SIZE_MAX - expert_input_stage_bytes) {
                    expert_input_sources_host = false;
                } else {
                    expert_input_stage_bytes += copy_bytes;
                }
                expert_input_sources_host = expert_input_sources_host &&
                        ggml_backend_buffer_is_host(cpu_tensor->buffer) &&
                        cpu_tensor->data != nullptr && gpu_tensor->data != nullptr;
            }

            size_t expert_input_stage_slot = 0;
            bool expert_input_use_async = false;
            if (expert_input_async_enabled && expert_input_sources_host &&
                    !expert_input_sources.empty() && expert_input_stage_bytes > 0) {
                expert_input_stage_slot = backend_ctx->expert_input_stage_sequence++ %
                        backend_ctx->expert_input_stages.size();
                expert_input_use_async = prepare_expert_input_stage(expert_input_stage_slot,
                        expert_input_stage_bytes, gpu_config.backend);
            }

            size_t expert_input_stage_offset = 0;
            for (const int source_index : expert_input_sources) {
                ggml_tensor * cpu_tensor = cpu_config.nodes[size_t(source_index)];
                ggml_tensor * gpu_tensor = gpu_config.nodes[size_t(source_index)];
                const size_t copy_bytes = ggml_nbytes(cpu_tensor);
                if (expert_input_use_async) {
                    auto & stage = backend_ctx->expert_input_stages[expert_input_stage_slot];
                    const auto enqueue_start = profile_meta ? std::chrono::steady_clock::now()
                                                            : std::chrono::steady_clock::time_point{};
                    std::memcpy(stage.bytes.data() + expert_input_stage_offset,
                            cpu_tensor->data, copy_bytes);
                    ggml_backend_tensor_set_async(gpu_config.backend, gpu_tensor,
                            stage.bytes.data() + expert_input_stage_offset, 0, copy_bytes);
                    expert_input_stage_offset += copy_bytes;
                    if (profile_meta) {
                        profile_expert_input_async_calls++;
                        profile_expert_input_async_bytes += copy_bytes;
                        profile_expert_input_async_enqueue_us += std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - enqueue_start).count();
                    }
                } else {
                    const auto sync_start = profile_meta ? std::chrono::steady_clock::now()
                                                         : std::chrono::steady_clock::time_point{};
                    ggml_backend_tensor_copy_async(cpu_config.backend, gpu_config.backend,
                            cpu_tensor, gpu_tensor);
                    if (profile_meta) {
                        profile_expert_input_sync_calls++;
                        profile_expert_input_sync_bytes += copy_bytes;
                        profile_expert_input_sync_us += std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - sync_start).count();
                    }
                }
                const char * trace = std::getenv("GGML_META_EXPERT_INPUT_SYNC_TRACE");
                if (trace != nullptr && trace[0] != '\0' && trace[0] != '0') {
                    std::fprintf(stderr, "[ggml-meta] expert input %s CPU->CUDA tensor=%s source_node=%d type=%s shape=[%lld,%lld,%lld,%lld] bytes=%zu contiguous=%d\n",
                            expert_input_use_async ? "queued asynchronously from pinned staging" : "synchronized",
                            cgraph->nodes[source_index]->name, source_index, ggml_type_name(cpu_tensor->type),
                            (long long) cpu_tensor->ne[0], (long long) cpu_tensor->ne[1],
                            (long long) cpu_tensor->ne[2], (long long) cpu_tensor->ne[3],
                            ggml_nbytes(cpu_tensor), ggml_is_contiguous(cpu_tensor));
                }
            }
            if (expert_input_use_async) {
                GGML_ASSERT(expert_input_stage_offset == expert_input_stage_bytes);
                auto & stage = backend_ctx->expert_input_stages[expert_input_stage_slot];
                ggml_backend_event_record(stage.event, gpu_config.backend);
                stage.event_recorded = true;
                static std::atomic_flag async_input_reported = ATOMIC_FLAG_INIT;
                if (!async_input_reported.test_and_set(std::memory_order_relaxed)) {
                    std::fprintf(stderr,
                            "[ggml-meta] CPU->CUDA expert inputs use pinned asynchronous staging slots=%zu\n",
                            backend_ctx->expert_input_stages.size());
                }
            }
            }
        }
    }
    GGML_ASSERT(pending_hybrid_moe_route_pair.empty());
    if (profile_meta) {
        uint64_t gpu_wait_us = 0;
        for (size_t j = 0; j < n_backends; j++) {
            if (ggml_backend_dev_type(ggml_backend_get_device(backend_ctx->backend_configs[j].backend)) !=
                    GGML_BACKEND_DEVICE_TYPE_CPU) {
                const auto sync_start = std::chrono::steady_clock::now();
                ggml_backend_synchronize(backend_ctx->backend_configs[j].backend);
                gpu_wait_us += std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - sync_start).count();
            }
        }
        const uint64_t total_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - profile_graph_start).count();
        std::fprintf(stderr, "[ggml-meta-profile] nodes=%d subgraphs=%zu cpu_submit_us=%llu gpu_sync_us=%llu fallback_allreduces=%zu fallback_us=%llu hybrid_reduces=%zu hybrid_wait_us=%llu hybrid_reduce_us=%llu moe_route_gathers=%zu moe_route_gather_bytes=%zu moe_route_gather_us=%llu expert_input_syncs=%zu expert_input_sync_bytes=%zu expert_input_sync_us=%llu expert_input_async_calls=%zu expert_input_async_bytes=%zu expert_input_async_enqueue_us=%llu expert_input_stage_wait_us=%llu single_owner_copies=%zu single_owner_copy_bytes=%zu single_owner_copy_us=%llu single_owner_async_copy_calls=%zu single_owner_async_copy_bytes=%zu single_owner_async_copy_enqueue_us=%llu total_us=%llu\n",
                cgraph->n_nodes, backend_ctx->n_subgraphs,
                (unsigned long long) profile_cpu_us,
                (unsigned long long) gpu_wait_us,
                profile_reduce_calls,
                (unsigned long long) profile_reduce_us,
                profile_hybrid_reduce_calls,
                (unsigned long long) profile_hybrid_wait_us,
                (unsigned long long) profile_hybrid_reduce_us,
                profile_moe_route_gather_calls,
                profile_moe_route_gather_bytes,
                (unsigned long long) profile_moe_route_gather_us,
                profile_expert_input_sync_calls,
                profile_expert_input_sync_bytes,
                (unsigned long long) profile_expert_input_sync_us,
                profile_expert_input_async_calls,
                profile_expert_input_async_bytes,
                (unsigned long long) profile_expert_input_async_enqueue_us,
                (unsigned long long) profile_expert_input_stage_wait_us,
                profile_single_owner_copy_calls,
                profile_single_owner_copy_bytes,
                (unsigned long long) profile_single_owner_copy_us,
                profile_single_owner_async_copy_calls,
                profile_single_owner_async_copy_bytes,
                (unsigned long long) profile_single_owner_async_copy_enqueue_us,
                (unsigned long long) total_us);
    }
    return GGML_STATUS_SUCCESS;
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_meta_context * backend_ctx = new ggml_backend_meta_context(dev, params);

    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_meta_guid();
    backend->iface   = ggml_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    return backend;
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}
