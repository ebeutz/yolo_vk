//! Rust bindings to depthai-core v2 (Luxonis OAK cameras), linked statically from a prebuilt
//! aarch64 build (see `build-prebuilt/`): no Python and no C++ toolchain needed on the Pi.
//!
//! The API covers what a frame source needs: listing devices and streaming the colour camera's
//! preview as interleaved RGB8.
//!
//! ```no_run
//! let mut cam = depthai::RgbCamera::open(&depthai::RgbConfig { width: 640, height: 360, fps: 25.0, ..Default::default() })?;
//! let mut buf = vec![0u8; cam.frame_len()];
//! while let Some(info) = cam.next_frame(&mut buf, None)? {
//!     println!("frame {} at {} us", info.sequence, info.timestamp_us);
//! }
//! # Ok::<(), depthai::Error>(())
//! ```
pub mod ffi;

use std::ffi::{CStr, CString, c_char};
use std::fmt;
use std::time::Duration;

/// A depthai error: the message of the C++ exception (or of the shim).
#[derive(Clone, Debug)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "depthai: {}", self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn last_error() -> Error {
    // SAFETY: dai_last_error returns a valid, NUL-terminated per-thread string.
    Error(unsafe { CStr::from_ptr(ffi::dai_last_error()) }.to_string_lossy().into_owned())
}

// c_char is i8 on some targets, u8 on aarch64.
#[allow(clippy::unnecessary_cast)]
fn c_field(b: &[c_char]) -> String {
    let bytes: Vec<u8> = b.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The depthai-core version the library was built from, e.g. "2.34.0".
pub fn version() -> &'static str {
    // SAFETY: a static NUL-terminated string.
    unsafe { CStr::from_ptr(ffi::dai_version()) }.to_str().unwrap_or("?")
}

/// A device found on USB (or the network).
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub mxid: String,
    pub name: String,
    /// "X_LINK_UNBOOTED", "X_LINK_BOOTLOADER", "X_LINK_BOOTED", ...
    pub state: String,
    pub protocol: String,
}

/// Every device that is available.
pub fn devices() -> Result<Vec<DeviceInfo>> {
    let mut cap = 8usize;
    loop {
        let mut buf = vec![ffi::dai_device_info { mxid: [0; 64], name: [0; 64], state: [0; 32], protocol: [0; 32] }; cap];
        // SAFETY: buf holds cap entries.
        let n = unsafe { ffi::dai_list_devices(buf.as_mut_ptr(), cap) };
        if n < 0 {
            return Err(last_error());
        }
        let n = n as usize;
        if n > cap {
            cap = n;
            continue;
        }
        return Ok(buf[..n]
            .iter()
            .map(|d| DeviceInfo { mxid: c_field(&d.mxid), name: c_field(&d.name), state: c_field(&d.state), protocol: c_field(&d.protocol) })
            .collect());
    }
}

/// Settings for [`RgbCamera::open`].
#[derive(Clone, Debug)]
pub struct RgbConfig {
    /// Device to open, by MX id or name; `None` opens the first available one.
    pub device: Option<String>,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    /// Camera board socket: 0 is CAM_A, the colour camera of an OAK-D.
    pub socket: i32,
    /// Frames the host queue keeps; when it is full the oldest is dropped.
    pub queue_size: u32,
    /// Limit the link to USB 2.
    pub usb2: bool,
}

impl Default for RgbConfig {
    fn default() -> Self {
        RgbConfig { device: None, width: 640, height: 360, fps: 30.0, socket: 0, queue_size: 4, usb2: false }
    }
}

/// Metadata of one frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameInfo {
    pub width: u32,
    pub height: u32,
    pub sequence: i64,
    /// Device timestamp in microseconds, synced to the host's monotonic clock.
    pub timestamp_us: i64,
}

/// A running pipeline: the colour camera's preview (interleaved RGB8, `width` x `height`) streamed to the host.
pub struct RgbCamera {
    raw: *mut ffi::dai_rgb_stream,
    width: u32,
    height: u32,
}

// SAFETY: the device and its queue may be used from any thread, one at a time (&mut self).
unsafe impl Send for RgbCamera {}

impl RgbCamera {
    /// Boots the device with the pipeline and starts the stream.
    pub fn open(cfg: &RgbConfig) -> Result<Self> {
        let mxid = match &cfg.device {
            Some(d) => Some(CString::new(d.as_str()).map_err(|_| Error("device id contains a NUL byte".into()))?),
            None => None,
        };
        let c = ffi::dai_rgb_config {
            mxid: mxid.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            width: cfg.width,
            height: cfg.height,
            fps: cfg.fps,
            socket: cfg.socket,
            queue_size: cfg.queue_size,
            usb2: cfg.usb2 as i32,
        };
        // SAFETY: c and the string it points to outlive the call.
        let raw = unsafe { ffi::dai_rgb_stream_open(&c) };
        if raw.is_null() {
            return Err(last_error());
        }
        Ok(RgbCamera { raw, width: cfg.width, height: cfg.height })
    }

    /// Bytes in one frame: width * height * 3.
    pub fn frame_len(&self) -> usize {
        self.width as usize * self.height as usize * 3
    }

    /// The opened device's MX id and USB speed ("SUPER", "HIGH", ...).
    pub fn device(&mut self) -> Result<(String, String)> {
        let mut mxid = [0 as c_char; 64];
        let mut speed = [0 as c_char; 32];
        // SAFETY: both buffers are as long as stated.
        if unsafe { ffi::dai_rgb_stream_device(self.raw, mxid.as_mut_ptr(), mxid.len(), speed.as_mut_ptr(), speed.len()) } < 0 {
            return Err(last_error());
        }
        Ok((c_field(&mxid), c_field(&speed)))
    }

    /// Waits for the next frame (for ever with `None`) and copies it into `buf`, which must hold
    /// [`frame_len`](Self::frame_len) bytes. Returns `Ok(None)` on timeout.
    pub fn next_frame(&mut self, buf: &mut [u8], timeout: Option<Duration>) -> Result<Option<FrameInfo>> {
        let ms = timeout.map_or(-1, |t| t.as_millis().min(i32::MAX as u128) as i32);
        let mut info = ffi::dai_frame_info::default();
        // SAFETY: buf is valid for buf.len() bytes; raw is a live stream.
        let r = unsafe { ffi::dai_rgb_stream_next(self.raw, buf.as_mut_ptr(), buf.len(), ms, &mut info) };
        match r {
            1 => Ok(Some(FrameInfo { width: info.width, height: info.height, sequence: info.sequence, timestamp_us: info.timestamp_us })),
            0 => Ok(None),
            _ => Err(last_error()),
        }
    }
}

impl Drop for RgbCamera {
    fn drop(&mut self) {
        // SAFETY: raw came from dai_rgb_stream_open and is closed once.
        unsafe { ffi::dai_rgb_stream_close(self.raw) }
    }
}
