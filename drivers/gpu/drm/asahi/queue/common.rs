// SPDX-License-Identifier: GPL-2.0-only OR MIT

//! Common queue functionality.
//!
//! Shared helpers used by the submission logic for multiple command types.

use crate::file;
use crate::fw::job::UserTimestamp;

use core::sync::atomic::{AtomicU64, Ordering};
use kernel::prelude::*;
use kernel::uapi;
use kernel::xarray;

// Apple G15 command descriptors share one kernel-global 64-bit ID counter and
// use an atomic LDADD of 1 for every Compute, 3D, and TA descriptor;
// JobMeta.uuid carries the low 32 bits. The controlled early-native write1337
// capture starts its first command at 0x01000023 on every fresh macOS guest
// boot. Seed the replay at that exact lifecycle value so the JobMeta and all
// microsequence UUID copies agree.
static G15_COMMAND_UUID: AtomicU64 = AtomicU64::new(0x0100_0023);

pub(super) fn next_g15_command_uuid() -> u32 {
    G15_COMMAND_UUID.fetch_add(1, Ordering::Relaxed) as u32
}

pub(super) fn get_timestamp_object(
    objects: Pin<&xarray::XArray<KBox<file::Object>>>,
    timestamp: uapi::drm_asahi_timestamp,
) -> Result<Option<UserTimestamp>> {
    if timestamp.handle == 0 {
        return Ok(None);
    }

    let guard = objects.lock();
    let object = guard
        .get(timestamp.handle.try_into()?)
        .ok_or(ENOENT)?
        .clone();
    core::mem::drop(guard);

    #[allow(irrefutable_let_patterns)]
    if let file::Object::TimestampBuffer(mapping) = object {
        let offset = timestamp.offset;
        if (offset.checked_add(8).ok_or(EINVAL)?) as usize > mapping.size() {
            return Err(ERANGE);
        }
        Ok(Some(UserTimestamp {
            mapping: mapping.clone(),
            offset: offset as usize,
        }))
    } else {
        Err(EINVAL)
    }
}
