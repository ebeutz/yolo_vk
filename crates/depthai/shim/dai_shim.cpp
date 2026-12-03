// C interface to depthai-core v2 for the Rust `depthai` crate. See dai_shim.h.
#include "dai_shim.h"

#include <chrono>
#include <cstring>
#include <memory>
#include <string>

#include <XLink/XLink.h>
#include <depthai/build/version.hpp>
#include <depthai/depthai.hpp>

namespace {
thread_local std::string g_err;

void set_err(const char* what) { g_err = what ? what : "unknown error"; }

void copy_str(char* dst, size_t cap, const std::string& s) {
    if(!dst || cap == 0) return;
    size_t n = s.size() < cap - 1 ? s.size() : cap - 1;
    std::memcpy(dst, s.data(), n);
    dst[n] = 0;
}

const char* usb_speed_name(dai::UsbSpeed s) {
    switch(s) {
        case dai::UsbSpeed::LOW: return "LOW";
        case dai::UsbSpeed::FULL: return "FULL";
        case dai::UsbSpeed::HIGH: return "HIGH";
        case dai::UsbSpeed::SUPER: return "SUPER";
        case dai::UsbSpeed::SUPER_PLUS: return "SUPER_PLUS";
        default: return "UNKNOWN";
    }
}
}  // namespace

struct dai_rgb_stream {
    std::unique_ptr<dai::Device> device;
    std::shared_ptr<dai::DataOutputQueue> queue;
};

extern "C" {

const char* dai_version(void) { return dai::build::VERSION; }

const char* dai_last_error(void) { return g_err.c_str(); }

int32_t dai_list_devices(dai_device_info* out, size_t cap) {
    try {
        auto devs = dai::Device::getAllAvailableDevices();
        for(size_t i = 0; i < devs.size() && i < cap; i++) {
            const auto& d = devs[i];
            copy_str(out[i].mxid, sizeof out[i].mxid, d.getMxId());
            copy_str(out[i].name, sizeof out[i].name, d.name);
            copy_str(out[i].state, sizeof out[i].state, XLinkDeviceStateToStr(d.state));
            copy_str(out[i].protocol, sizeof out[i].protocol, XLinkProtocolToStr(d.protocol));
        }
        return static_cast<int32_t>(devs.size());
    } catch(const std::exception& e) {
        set_err(e.what());
    } catch(...) {
        set_err("unknown C++ exception");
    }
    return -1;
}

dai_rgb_stream* dai_rgb_stream_open(const dai_rgb_config* cfg) {
    try {
        if(!cfg || cfg->width == 0 || cfg->height == 0) {
            set_err("width and height must be nonzero");
            return nullptr;
        }
        dai::Pipeline pipeline;
        auto cam = pipeline.create<dai::node::ColorCamera>();
        cam->setBoardSocket(static_cast<dai::CameraBoardSocket>(cfg->socket));
        cam->setResolution(dai::ColorCameraProperties::SensorResolution::THE_1080_P);
        cam->setPreviewSize(static_cast<int>(cfg->width), static_cast<int>(cfg->height));
        cam->setInterleaved(true);
        cam->setColorOrder(dai::ColorCameraProperties::ColorOrder::RGB);
        if(cfg->fps > 0) cam->setFps(cfg->fps);
        auto xout = pipeline.create<dai::node::XLinkOut>();
        xout->setStreamName("rgb");
        cam->preview.link(xout->input);

        auto speed = cfg->usb2 ? dai::UsbSpeed::HIGH : dai::UsbSpeed::SUPER;
        std::unique_ptr<dai::Device> device;
        if(cfg->mxid && cfg->mxid[0]) {
            dai::DeviceInfo info(cfg->mxid);
            device = std::make_unique<dai::Device>(pipeline, info, speed);
        } else {
            device = std::make_unique<dai::Device>(pipeline, speed);
        }
        auto stream = new dai_rgb_stream;
        stream->queue = device->getOutputQueue("rgb", cfg->queue_size ? cfg->queue_size : 4, false);
        stream->device = std::move(device);
        return stream;
    } catch(const std::exception& e) {
        set_err(e.what());
    } catch(...) {
        set_err("unknown C++ exception");
    }
    return nullptr;
}

int32_t dai_rgb_stream_next(dai_rgb_stream* s, uint8_t* out, size_t len, int32_t timeout_ms, dai_frame_info* info) {
    try {
        std::shared_ptr<dai::ImgFrame> f;
        if(timeout_ms < 0) {
            f = s->queue->get<dai::ImgFrame>();
        } else {
            bool timed_out = false;
            f = s->queue->get<dai::ImgFrame>(std::chrono::milliseconds(timeout_ms), timed_out);
            if(timed_out) return 0;
        }
        if(!f) {
            set_err("the device closed the stream");
            return -1;
        }
        const auto& data = f->getData();
        if(data.size() > len) {
            set_err(("frame of " + std::to_string(data.size()) + " bytes does not fit the buffer of " + std::to_string(len)).c_str());
            return -1;
        }
        std::memcpy(out, data.data(), data.size());
        if(info) {
            info->width = f->getWidth();
            info->height = f->getHeight();
            info->sequence = f->getSequenceNum();
            info->timestamp_us = std::chrono::duration_cast<std::chrono::microseconds>(f->getTimestamp().time_since_epoch()).count();
        }
        return 1;
    } catch(const std::exception& e) {
        set_err(e.what());
    } catch(...) {
        set_err("unknown C++ exception");
    }
    return -1;
}

int32_t dai_rgb_stream_device(dai_rgb_stream* s, char* mxid, size_t mxid_len, char* usb_speed, size_t speed_len) {
    try {
        copy_str(mxid, mxid_len, s->device->getMxId());
        copy_str(usb_speed, speed_len, usb_speed_name(s->device->getUsbSpeed()));
        return 0;
    } catch(const std::exception& e) {
        set_err(e.what());
    } catch(...) {
        set_err("unknown C++ exception");
    }
    return -1;
}

void dai_rgb_stream_close(dai_rgb_stream* s) {
    try {
        delete s;
    } catch(...) {
    }
}

}  // extern "C"
