"""
Threads of the numerical libraries inside the processes of a pool.

A pool is the parallelism of the run: every worker is one process on one core. The linear algebra of numpy and scipy
(BLAS) starts a thread per core by default in each of them, so a pool of 8 workers on 8 cores can run 64 threads that
wait for one another. How much it costs depends on the size of the matrices (a decomposition of 1200 x 169 was 200 times
slower with the threads free, the 2 column fits of the exomoon search ~6 %), but one thread per worker is never worse
for the workers, which is why every pool of the package starts with ``one_blas_thread_per_worker``.
"""


def one_blas_thread_per_worker(*_):
    """Pool initializer: the BLAS library of this process works with one thread. Without threadpoolctl it does nothing."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    # Called without ``with``: the limit stays for the life of the worker process.
    threadpool_limits(limits=1, user_api="blas")
