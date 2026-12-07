//! Fork handling for blocking numeric kernels. Neither the child hook nor
//! the inherited path may acquire a lock owned by a vanished parent thread.
use std::sync::atomic::{AtomicI32, Ordering};

// Positive values are Unix PIDs. While registration is in flight (or if it
// failed), the PID alone suffices to detect a fork, even during pool startup.
const UNUSED: i32 = 0;
const WATCHING: i32 = -1;
const INHERITED: i32 = -2;
static OWNER: AtomicI32 = AtomicI32::new(UNUSED);

extern "C" fn after_fork() {
    OWNER.store(INHERITED, Ordering::Relaxed);
}

#[inline]
pub(super) fn inherited_pool() -> bool {
    match OWNER.load(Ordering::Relaxed) {
        WATCHING => false,
        INHERITED => true,
        owner => check_owner(owner),
    }
}

#[cold]
fn check_owner(owner: i32) -> bool {
    let pid = std::process::id() as i32;
    if owner != UNUSED {
        return owner != pid;
    }
    match OWNER.compare_exchange(UNUSED, pid, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            // SAFETY: the child callback has static lifetime and performs only
            // a lock-free atomic store. Registration runs in normal execution.
            if unsafe { libc::pthread_atfork(None, None, Some(after_fork)) } == 0 {
                OWNER.store(WATCHING, Ordering::Relaxed);
            }
            false
        }
        Err(state) => state != WATCHING && state != pid,
    }
}
