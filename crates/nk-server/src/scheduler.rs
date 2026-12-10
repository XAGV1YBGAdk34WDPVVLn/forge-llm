//! Fair FIFO request scheduler with cooperative queue cancellation and live telemetry.
//!
//! Ensures multiple concurrent terminals / subagents share the GPU cleanly:
//! - Strictly FIFO turn-taking (prevents mutex starvation)
//! - Immediate cancellation if an HTTP/SSE client disconnects while waiting in queue
//! - Live queue-depth, active-slot, completed, cancelled, and average queue wait telemetry
//!   exposed on `GET /api/cache/stats` and `GET /api/diagnostics`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct SchedulerStats {
    pub max_concurrent: usize,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub total_completed: u64,
    pub total_cancelled: u64,
    pub avg_queue_wait_ms: f64,
}

#[derive(Debug)]
struct Inner {
    max_concurrent: usize,
    active: usize,
    next_id: u64,
    queue: VecDeque<u64>,
    total_acquired: u64,
    total_completed: u64,
    total_cancelled: u64,
    total_wait_ms: f64,
}

#[derive(Debug)]
pub struct RequestScheduler {
    inner: Mutex<Inner>,
    cvar: Condvar,
}

/// RAII lease representing an active inference slot. Releases the slot & wakes the next queued client on drop.
#[derive(Debug)]
pub struct SchedulerTicket {
    scheduler: Arc<RequestScheduler>,
}

impl Drop for SchedulerTicket {
    fn drop(&mut self) {
        if let Ok(mut g) = self.scheduler.inner.lock() {
            g.active = g.active.saturating_sub(1);
            g.total_completed += 1;
            self.scheduler.cvar.notify_all();
        }
    }
}

impl RequestScheduler {
    pub fn new(max_concurrent: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Inner {
                max_concurrent: max_concurrent.max(1),
                active: 0,
                next_id: 1,
                queue: VecDeque::new(),
                total_acquired: 0,
                total_completed: 0,
                total_cancelled: 0,
                total_wait_ms: 0.0,
            }),
            cvar: Condvar::new(),
        })
    }

    /// True if all active slots are currently occupied (a new caller will wait in queue).
    pub fn is_busy(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.active >= g.max_concurrent || !g.queue.is_empty())
            .unwrap_or(false)
    }

    /// Enqueue and wait fairly for an inference slot.
    /// Returns `None` immediately if `cancel` becomes true while waiting.
    pub fn acquire(self: &Arc<Self>, cancel: &AtomicBool) -> Option<SchedulerTicket> {
        let t0 = Instant::now();
        let mut g = self.inner.lock().ok()?;
        let id = g.next_id;
        g.next_id += 1;
        g.queue.push_back(id);

        loop {
            if cancel.load(Ordering::Relaxed) {
                g.queue.retain(|&x| x != id);
                g.total_cancelled += 1;
                self.cvar.notify_all();
                return None;
            }
            if g.active < g.max_concurrent && g.queue.front().copied() == Some(id) {
                g.queue.pop_front();
                g.active += 1;
                g.total_acquired += 1;
                g.total_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
                return Some(SchedulerTicket {
                    scheduler: Arc::clone(self),
                });
            }
            let (guard, _) = self.cvar.wait_timeout(g, Duration::from_millis(20)).ok()?;
            g = guard;
        }
    }

    pub fn snapshot(&self) -> SchedulerStats {
        match self.inner.lock() {
            Ok(g) => SchedulerStats {
                max_concurrent: g.max_concurrent,
                active_requests: g.active,
                queued_requests: g.queue.len(),
                total_completed: g.total_completed,
                total_cancelled: g.total_cancelled,
                avg_queue_wait_ms: if g.total_acquired > 0 {
                    (g.total_wait_ms / g.total_acquired as f64 * 100.0).round() / 100.0
                } else {
                    0.0
                },
            },
            Err(_) => SchedulerStats {
                max_concurrent: 1,
                active_requests: 0,
                queued_requests: 0,
                total_completed: 0,
                total_cancelled: 0,
                avg_queue_wait_ms: 0.0,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn fifo_order_and_telemetry_work() {
        let sched = RequestScheduler::new(1);
        let c0 = AtomicBool::new(false);
        let t0 = sched.acquire(&c0).expect("slot 0");
        assert!(sched.is_busy());
        assert_eq!(sched.snapshot().active_requests, 1);

        let order = Arc::new(Mutex::new(Vec::new()));
        let mut handles = Vec::new();
        for idx in 1..=3 {
            let s = Arc::clone(&sched);
            let ord = Arc::clone(&order);
            handles.push(thread::spawn(move || {
                let c = AtomicBool::new(false);
                let _tk = s.acquire(&c).unwrap();
                ord.lock().unwrap().push(idx);
            }));
            // Give each thread a tiny window to enqueue in order
            thread::sleep(Duration::from_millis(15));
        }
        assert_eq!(sched.snapshot().queued_requests, 3);
        drop(t0);
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(*order.lock().unwrap(), vec![1, 2, 3]);
        let st = sched.snapshot();
        assert_eq!(st.active_requests, 0);
        assert_eq!(st.queued_requests, 0);
        assert_eq!(st.total_completed, 4);
        assert_eq!(st.total_cancelled, 0);
    }

    #[test]
    fn queued_request_cancels_cooperatively() {
        let sched = RequestScheduler::new(1);
        let c0 = AtomicBool::new(false);
        let t0 = sched.acquire(&c0).unwrap();

        let c1 = Arc::new(AtomicBool::new(false));
        let c1_bg = Arc::clone(&c1);
        let s_bg = Arc::clone(&sched);
        let h = thread::spawn(move || s_bg.acquire(&c1_bg).is_some());
        thread::sleep(Duration::from_millis(25));
        assert_eq!(sched.snapshot().queued_requests, 1);
        c1.store(true, Ordering::Relaxed);
        assert!(!h.join().unwrap());

        drop(t0);
        let st = sched.snapshot();
        assert_eq!(st.total_cancelled, 1);
        assert_eq!(st.total_completed, 1);
    }

    #[test]
    fn multi_slot_concurrency_respects_max_concurrent_cap() {
        use std::sync::atomic::AtomicUsize;
        let sched = RequestScheduler::new(2);
        let peak = Arc::new(AtomicUsize::new(0));
        let cur = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let s = Arc::clone(&sched);
            let p = Arc::clone(&peak);
            let c = Arc::clone(&cur);
            handles.push(thread::spawn(move || {
                let cancel = AtomicBool::new(false);
                let _tk = s.acquire(&cancel).unwrap();
                let now = c.fetch_add(1, Ordering::SeqCst) + 1;
                p.fetch_max(now, Ordering::SeqCst);
                thread::sleep(Duration::from_millis(8));
                c.fetch_sub(1, Ordering::SeqCst);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(peak.load(Ordering::SeqCst) <= 2);
        let st = sched.snapshot();
        assert_eq!(st.active_requests, 0);
        assert_eq!(st.queued_requests, 0);
        assert_eq!(st.total_completed, 8);
    }
}
