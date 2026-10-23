//! GPU memory paging (`--gpu-paging`): every GPU allocation comes from a pool of CUDA managed memory, which the
//! driver pages between the GPU and system RAM on demand. A run that needs more than the GPU holds then slows down
//! (pages go back and forth over PCIe) instead of running out of memory; one that fits runs about as before.
//!
//! candle allocates with `cuMemAllocAsync`, which only ever draws from the device's pinned (device-only) pool,
//! even when a managed pool is made the device's current one. So this module defines `cuMemAllocAsync` itself:
//! candle links the CUDA driver directly, and a function in the executable takes precedence over the driver
//! library's. With paging on it allocates from the managed pool (`cuMemAllocFromPoolAsync`); otherwise it calls
//! the driver's own `cuMemAllocAsync`, found with `cuGetProcAddress`. Freeing (`cuMemFreeAsync`) works for both.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, Ordering};

use candle_core::cuda::cudarc::driver::sys;

/// The managed pool allocations come from, null while paging is off.
static POOL: AtomicPtr<sys::CUmemPoolHandle_st> = AtomicPtr::new(std::ptr::null_mut());

/// The managed pool, when paging is on.
pub fn pool() -> Option<sys::CUmemoryPool> {
    let p = POOL.load(Ordering::Acquire);
    (!p.is_null()).then_some(p)
}

/// Turns paging on for the GPU of `d`: allocations from here on are managed memory that prefers that GPU. Freed
/// memory stays in the pool unless `trim` (like the device pool, see `tune_cuda`).
pub fn enable(d: &candle_core::CudaDevice, trim: bool) -> Result<(), String> {
    if pool().is_some() {
        return Ok(());
    }
    let ctx = d.cuda_stream().context().clone();
    ctx.bind_to_thread().map_err(|e| e.to_string())?;
    let dev = ctx.cu_device();
    let check = |r: sys::CUresult, what: &str| if r == sys::CUresult::CUDA_SUCCESS { Ok(()) } else { Err(format!("{what}: {r:?}")) };
    unsafe {
        let mut concurrent = 0i32;
        check(sys::cuDeviceGetAttribute(&mut concurrent, sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS, dev), "reading the GPU's attributes")?;
        if concurrent == 0 {
            return Err("this GPU or system can't page managed memory (no concurrent managed access; Windows doesn't have it)".into());
        }
        // Managed pools need no IPC handles, no size limit and no decompression: all zero, as `zeroed` leaves them.
        let mut props: sys::CUmemPoolProps = std::mem::zeroed();
        props.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_MANAGED;
        props.handleTypes = sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE;
        props.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        props.location.__bindgen_anon_1.id = dev;
        let mut pool = std::ptr::null_mut();
        check(sys::cuMemPoolCreate(&mut pool, &props), "creating a managed memory pool (needs CUDA 13)")?;
        if !trim {
            let mut keep = u64::MAX;
            let _ = sys::cuMemPoolSetAttribute(pool, sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &mut keep as *mut u64 as *mut _);
        }
        POOL.store(pool, Ordering::Release);
    }
    Ok(())
}

type AllocAsync = unsafe extern "C" fn(*mut sys::CUdeviceptr, usize, sys::CUstream) -> sys::CUresult;

/// The driver's own `cuMemAllocAsync`.
fn driver_alloc() -> Option<AllocAsync> {
    static F: OnceLock<Option<AllocAsync>> = OnceLock::new();
    *F.get_or_init(|| unsafe {
        let mut f = std::ptr::null_mut();
        let mut status = sys::CUdriverProcAddressQueryResult::CU_GET_PROC_ADDRESS_SUCCESS;
        let r = sys::cuGetProcAddress_v2(c"cuMemAllocAsync".as_ptr(), &mut f, 11020, 0, &mut status);
        (r == sys::CUresult::CUDA_SUCCESS && !f.is_null()).then(|| std::mem::transmute::<*mut std::ffi::c_void, AllocAsync>(f))
    })
}

/// Stands in for the driver's `cuMemAllocAsync` (see the module notes).
///
/// # Safety
/// As the driver's: `dptr` must be valid to write and `stream` a stream of the current context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cuMemAllocAsync(dptr: *mut sys::CUdeviceptr, bytesize: usize, stream: sys::CUstream) -> sys::CUresult {
    unsafe {
        match pool() {
            Some(p) => sys::cuMemAllocFromPoolAsync(dptr, bytesize, p, stream),
            None => match driver_alloc() {
                Some(f) => f(dptr, bytesize, stream),
                None => sys::CUresult::CUDA_ERROR_NOT_FOUND,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use candle_core::cuda::cudarc::driver::sys;
    use candle_core::{DType, Device, Tensor};

    fn is_managed(t: &Tensor) -> bool {
        use candle_core::cuda::cudarc::driver::DevicePtr;
        let (s, _) = t.storage_and_layout();
        let candle_core::Storage::Cuda(c) = &*s else { panic!("not on the GPU") };
        let slice = c.as_cuda_slice::<f32>().unwrap();
        let (ptr, _sync) = slice.device_ptr(slice.stream());
        let mut managed = 0u32;
        let r = unsafe { sys::cuPointerGetAttribute(&mut managed as *mut u32 as *mut _, sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_IS_MANAGED, ptr) };
        assert_eq!(r, sys::CUresult::CUDA_SUCCESS);
        managed == 1
    }

    /// Before paging, candle's tensors are ordinary device memory (the stand-in passes through to the driver); after,
    /// managed memory, and they still compute. Needs the GPU: `cargo test --release gpu_paging -- --ignored`.
    #[test]
    #[ignore]
    fn gpu_paging_makes_allocations_managed() {
        let dev = Device::new_cuda(0).unwrap();
        let Device::Cuda(d) = &dev else { unreachable!() };
        let before = Tensor::zeros(1000, DType::F32, &dev).unwrap();
        assert!(!is_managed(&before));
        super::enable(d, false).unwrap();
        let x = Tensor::arange(0f32, 1000.0, &dev).unwrap().reshape((10, 100)).unwrap();
        assert!(is_managed(&x));
        let y = x.matmul(&x.t().unwrap()).unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap() as f64;
        // The sum of x·xᵀ is |Σ_i row_i|², the squared column sums added up.
        let expect: f64 = (0..100).map(|j| (0..10).map(|i| (i * 100 + j) as f64).sum::<f64>().powi(2)).sum();
        assert!((y - expect).abs() / expect < 1e-4, "{y} vs {expect}");
        drop(before);
    }

    /// Allocates and fills `gb` GB more than the GPU has free, and reads it all back. Needs the GPU to itself:
    /// `PAGING_GB=4 cargo test --release gpu_paging_oversubscribes -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn gpu_paging_oversubscribes() {
        let dev = Device::new_cuda(0).unwrap();
        let Device::Cuda(d) = &dev else { unreachable!() };
        super::enable(d, true).unwrap();
        let (mut free, mut total) = (0usize, 0usize);
        unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) };
        let extra: f64 = std::env::var("PAGING_GB").ok().and_then(|s| s.parse().ok()).unwrap_or(2.0);
        let want = free + (extra * 1e9) as usize;
        let chunk = 1usize << 28;
        let t0 = std::time::Instant::now();
        let parts: Vec<Tensor> = (0..want.div_ceil(chunk)).map(|i| Tensor::full(i as f32, chunk / 4, &dev).unwrap()).collect();
        let sums: Vec<f32> = parts.iter().map(|p| p.sum_all().unwrap().to_scalar::<f32>().unwrap()).collect();
        eprintln!("{:.1} GB on a GPU with {:.1} GB free of {:.1}: filled and summed in {:.1} s", (parts.len() * chunk) as f64 / 1e9, free as f64 / 1e9, total as f64 / 1e9, t0.elapsed().as_secs_f64());
        for (i, s) in sums.iter().enumerate() {
            let expect = i as f64 * (chunk / 4) as f64;
            assert!((*s as f64 - expect).abs() <= 1e-3 * expect.max(1.0), "part {i}: {s} vs {expect}");
        }
    }
}

