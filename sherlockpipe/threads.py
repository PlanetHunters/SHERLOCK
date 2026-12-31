"""
Threads of the numerical libraries inside the processes of a pool.

A pool is the parallelism of the run: every worker is one process on one core. The linear algebra of numpy and scipy
(BLAS) and the parallel kernels of numba (wotan, TLS) start a thread per core by default in each of them, so a pool of 8
workers on 8 cores can run 64 threads that wait for one another. How much it costs depends on the size of the operations
(a decomposition of 1200 x 169 was 200 times slower with the threads free, the 2 column fits of the exomoon search ~6 %),
but one thread per worker is never worse for the workers, which is why every pool of the package starts with
``one_blas_thread_per_worker``.
"""
import numba


def one_blas_thread_per_worker(*_):
    """
    Pool initializer: the BLAS library and the numba kernels of this process work with one thread. Without threadpoolctl
    the BLAS library is left as it is.
    """
    # threadpoolctl does not reach the workqueue layer of numba
    numba.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    # Called without ``with``: the limit stays for the life of the worker process.
    threadpool_limits(limits=1, user_api="blas")
