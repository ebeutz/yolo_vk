/* C interface to the parts of depthai-core v2 that the Rust `depthai` crate uses.
 * Every function catches C++ exceptions; on failure it returns NULL / a negative
 * value and dai_last_error() gives the message (per thread). */
#ifndef DAI_SHIM_H
#define DAI_SHIM_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct dai_device_info {
    char mxid[64];
    char name[64];
    char state[32];
    char protocol[32];
} dai_device_info;

typedef struct dai_rgb_config {
    const char* mxid;   /* device to open (MX id or name); NULL or "" = first available */
    uint32_t width;     /* preview size in pixels */
    uint32_t height;
    float fps;          /* sensor frame rate */
    int32_t socket;     /* camera board socket: 0 = CAM_A (the RGB camera on an OAK-D) */
    uint32_t queue_size;/* host queue length; when full the oldest frame is dropped */
    int32_t usb2;       /* nonzero: limit the link to USB 2 (high speed) */
} dai_rgb_config;

typedef struct dai_frame_info {
    uint32_t width;
    uint32_t height;
    int64_t sequence;
    int64_t timestamp_us; /* device timestamp, synced to the host steady clock */
} dai_frame_info;

typedef struct dai_rgb_stream dai_rgb_stream;

const char* dai_version(void);
const char* dai_last_error(void);
/* Writes up to cap entries and returns how many devices there are, or -1. */
int32_t dai_list_devices(dai_device_info* out, size_t cap);
dai_rgb_stream* dai_rgb_stream_open(const dai_rgb_config* cfg);
/* 1: a frame was copied to out (len must be at least width*height*3); 0: timeout; -1: error.
 * timeout_ms < 0 waits for ever. */
int32_t dai_rgb_stream_next(dai_rgb_stream* s, uint8_t* out, size_t len, int32_t timeout_ms, dai_frame_info* info);
/* Writes the opened device's MX id and USB speed ("SUPER", "HIGH", ...). */
int32_t dai_rgb_stream_device(dai_rgb_stream* s, char* mxid, size_t mxid_len, char* usb_speed, size_t speed_len);
void dai_rgb_stream_close(dai_rgb_stream* s);

#ifdef __cplusplus
}
#endif
#endif
