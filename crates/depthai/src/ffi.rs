//! Raw declarations of the C shim (`shim/dai_shim.h`).
use std::ffi::c_char;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct dai_device_info {
    pub mxid: [c_char; 64],
    pub name: [c_char; 64],
    pub state: [c_char; 32],
    pub protocol: [c_char; 32],
}

#[repr(C)]
pub struct dai_rgb_config {
    pub mxid: *const c_char,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub socket: i32,
    pub queue_size: u32,
    pub usb2: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct dai_frame_info {
    pub width: u32,
    pub height: u32,
    pub sequence: i64,
    pub timestamp_us: i64,
}

#[repr(C)]
pub struct dai_rgb_stream {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn dai_version() -> *const c_char;
    pub fn dai_last_error() -> *const c_char;
    pub fn dai_list_devices(out: *mut dai_device_info, cap: usize) -> i32;
    pub fn dai_rgb_stream_open(cfg: *const dai_rgb_config) -> *mut dai_rgb_stream;
    pub fn dai_rgb_stream_next(s: *mut dai_rgb_stream, out: *mut u8, len: usize, timeout_ms: i32, info: *mut dai_frame_info) -> i32;
    pub fn dai_rgb_stream_device(s: *mut dai_rgb_stream, mxid: *mut c_char, mxid_len: usize, usb_speed: *mut c_char, speed_len: usize) -> i32;
    pub fn dai_rgb_stream_close(s: *mut dai_rgb_stream);
}
