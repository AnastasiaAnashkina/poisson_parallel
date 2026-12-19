#include <mpi.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#define REDUCE_THREADS 256 //максимальное кол-во потоков в блоке для редукции
#define REDUCE_BLOCKS 128
#define REDUCE_PARTIALS (REDUCE_THREADS * REDUCE_BLOCKS)
#define STENCIL_BX 16 //размер блока в пятиточечной схеме 
#define STENCIL_BY 16

static double min2(double a, double b) { return a < b ? a : b; }
static double max2(double a, double b) { return a > b ? a : b; }

static double clock_seconds(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1.e-6;
}

/* Ошибка CUDA прерывает все MPI-процессы, чтобы остальные не зависли в обменах. */
static void cuda_fail(cudaError_t result, const char *expr, const char *file, int line) {
    if (result != cudaSuccess) {
        int rank = -1;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        fprintf(stderr, "CUDA_ERROR rank=%d %s:%d %s: %s\n",
                rank, file, line, expr, cudaGetErrorString(result));
        fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 2);
        exit(2);
    }
}
#define CUDA_CHECK(call) cuda_fail((call), #call, __FILE__, __LINE__)

static void mpi_fail(const char *message) {
    int rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    fprintf(stderr, "MPI/CODE_ERROR rank=%d: %s\n", rank, message);
    fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 3);
    exit(3);
}

static void *checked_calloc(size_t count, size_t size) {
    if (size && count > SIZE_MAX / size) mpi_fail("host allocation size overflow");
    void *p = calloc(count, size);
    if (!p) mpi_fail("not enough host memory");
    return p;
}

static int parse_int(const char *s) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (!s || !*s || *end || errno == ERANGE || v < 2 || v > INT_MAX) return -1;
    return (int)v;
}

/* Счётчики разных видов работы CUDA; K_REDUCE включает оба этапа редукции. */
enum KernelKind {
    K_INITIAL = 0, K_APPLY, K_REDUCE, K_UPDATE, K_DIRECTION,
    K_RESTART, K_RESIDUAL, K_HALO, K_COUNT
};
static const char *kernel_names[K_COUNT] = {
    "init_vectors", "apply_A", "reductions", "update_w_r_z", "update_p",
    "rollback", "final_residual", "halo_pack_unpack"
};

typedef struct {
    double kernel_s[K_COUNT]; //Для каждой категории ядер
    double h2d_s, d2h_s, mpi_halo_s, mpi_reduce_s, cpu_reduce_s;
    long kernel_calls[K_COUNT];//КОл-во запусков ядер
    long halo_calls, reduction_calls;
} Timings;

typedef struct {
    MPI_Comm comm;
    int rank, processes, dims[2], coords[2], left, right, bottom, top;
    int M, N, nx, ny, first_i, first_j, global_n;
    int gpu_id, gpu_count, local_rank, local_processes;
    int profile; //Флаг - детальное измерение времени ядер
    double x0, y0, hx, hy, sx, sy, eps, area;
    size_t elements, bytes;
    char gpu_name[256], gpu_bus[32];

    /* CPU */
    double *h_diag, *h_b;

    /* GPU */
    double *d_diag, *d_b, *d_w, *d_r, *d_z, *d_p, *d_Ap;

    double *d_partial1, *d_partial2;
    double *h_partial2;

    double *d_send_left, *d_send_right, *d_recv_left, *d_recv_right;
    double *h_send_left, *h_send_right, *h_recv_left, *h_recv_right;
    double *h_send_bottom, *h_send_top, *h_recv_bottom, *h_recv_top;

    cudaEvent_t event_start, event_stop;
    Timings timing;
} Problem;

typedef struct {
    int iterations, converged, restarts;
    double change_norm, relative_residual, seconds;
} Stats;

static size_t at(const Problem *g, int i, int j) {
    return (size_t)j * (size_t)(g->nx + 2) + (size_t)i;
}

static double v0(double x, double y) { return sin(x + y); }

static double cell_area(double x_left, double x_right,
                        double y_bottom, double y_top) {
    double xl = max2(x_left, 0.0), xr = min2(x_right, 3.0);
    double yl = max2(y_bottom, 0.0), yr = min2(y_top, 3.0);
    if (xl >= xr || yl >= yr) return 0.0;
    double x_full = (9.0 - yr) / 3.0;
    double x_empty = (9.0 - yl) / 3.0;
    double width = max2(0.0, min2(xr, x_full) - xl);
    double area = width * (yr - yl);
    double a = max2(xl, x_full), b = min2(xr, x_empty);
    if (b > a) area += (b - a) * (9.0 - yl - 1.5 * (a + b));
    return max2(0.0, min2(area, (x_right - x_left) * (y_top - y_bottom)));
}

static int choose_grid(int M, int N, int processes, int dims[2]) {
    double best = HUGE_VAL;
    int found = 0;
    for (int px = 1; px <= processes; ++px) {
        if (processes % px) continue;
        int py = processes / px;
        if (M / px < 2 || N / py < 2) continue;
        double xmin = (double)(M / px + 1);
        double xmax = (double)((M + px - 1) / px + 1);
        double ymin = (double)(N / py + 1);
        double ymax = (double)((N + py - 1) / py + 1);
        if (xmax > 2.0 * ymin || ymax > 2.0 * xmin) continue;
        double score = max2(fabs(log(xmin / ymax)), fabs(log(xmax / ymin)));
        if (!found || score < best - 1.e-12) {
            best = score;
            dims[0] = py;
            dims[1] = px;
            found = 1;
        }
    }
    return found;
}

static void split_cells(int count, int parts, int pos, int *start, int *length) {
    int base = count / parts, remainder = count % parts;
    *start = pos * base + (pos < remainder ? pos : remainder);
    *length = base + (pos < remainder);
}

__global__ static void initial_vectors_kernel(const double *b, const double *diag,
                                              double *r, double *z, double *p,
                                              int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > nx || j > ny) return;
    size_t k = (size_t)j * (size_t)(nx + 2) + (size_t)i;
    double rv = b[k];
    double zv = rv / diag[k];
    r[k] = rv;
    z[k] = zv;
    p[k] = zv;
}

__global__ static void apply_A_kernel(const double *v, const double *diag,
                                      double *Av, int nx, int ny,
                                      double sx, double sy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > nx || j > ny) return;
    size_t L = (size_t)nx + 2, k = (size_t)j * L + (size_t)i;
    Av[k] = diag[k] * v[k]
          - sx * v[k - 1] - sx * v[k + 1]
          - sy * v[k - L] - sy * v[k + L];
}

__global__ static void update_w_r_z_kernel(double *w, double *r, double *z,
                                           const double *p, const double *Ap,
                                           const double *diag, double alpha,
                                           int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > nx || j > ny) return;
    size_t k = (size_t)j * (size_t)(nx + 2) + (size_t)i;
    w[k] += alpha * p[k];
    double rv = r[k] - alpha * Ap[k];
    r[k] = rv;
    z[k] = rv / diag[k];
}

__global__ static void update_p_kernel(double *p, const double *z,
                                       double beta, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > nx || j > ny) return;
    size_t k = (size_t)j * (size_t)(nx + 2) + (size_t)i;
    p[k] = z[k] + beta * p[k];
}

/* Откат при нарушении усл сходимости*/
__global__ static void rollback_kernel(double *w, double *r, double *z,
                                       double *p, const double *Ap,
                                       const double *diag, double alpha,
                                       int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > nx || j > ny) return;
    size_t k = (size_t)j * (size_t)(nx + 2) + (size_t)i;
    w[k] -= alpha * p[k];
    double rv = r[k] + alpha * Ap[k];
    r[k] = rv;
    double zv = rv / diag[k];
    z[k] = zv;
    p[k] = zv;
}

//b - Aw
__global__ static void residual_kernel(const double *b, const double *Aw, 
                                       double *r, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > nx || j > ny) return;
    size_t k = (size_t)j * (size_t)(nx + 2) + (size_t)i;
    r[k] = b[k] - Aw[k];
}

__global__ static void pack_columns_kernel(const double *v, double *out_left,
                                           double *out_right, int nx, int ny) {
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1; //Один поток отвечает за одну строку
    if (j > ny) return;
    size_t L = (size_t)nx + 2;
    out_left[j - 1] = v[(size_t)j * L + 1];
    out_right[j - 1] = v[(size_t)j * L + nx];
}

/* Распаковка полученных столбцов в halo-ячейки i=0 и i=nx+1. */
__global__ static void unpack_columns_kernel(double *v, const double *in_left,
                                             const double *in_right, int nx, int ny,
                                             int has_left, int has_right) { //флаги существования такого соседа
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (j > ny) return;
    size_t L = (size_t)nx + 2;
    if (has_left) v[(size_t)j * L] = in_left[j - 1];
    if (has_right) v[(size_t)j * L + nx + 1] = in_right[j - 1];
}

__global__ static void reduce_stage1_kernel(const double *a, const double *b,
                                            const double *c, double *partial,
                                            int nx, int ny, int mode) {
    int i0 = blockIdx.x * blockDim.x + threadIdx.x + 1;

    int col_stride = gridDim.x * blockDim.x;

    int row_stride = gridDim.y;

    size_t L = (size_t)nx + 2;

    double sum = 0.0;

    if (mode == 0) {
        // blockIdx.y выбирает стартовую строку; далее берём каждую row_stride-ю.
        for (int j = blockIdx.y + 1; j <= ny; j += row_stride) {
            // Индекс начала строки j в одномерном массиве с halo.
            size_t row = (size_t)j * L;
            for (int i = i0; i <= nx; i += col_stride) {
                size_t k = row + (size_t)i;
                sum += a[k] * b[k];
            }
        }
    } else {
        for (int j = blockIdx.y + 1; j <= ny; j += row_stride) {
            size_t row = (size_t)j * L; 
            for (int i = i0; i <= nx; i += col_stride) {
                size_t k = row + (size_t)i; 
                sum += (a[k] + b[k]) * c[k];
            }
        }
    }

    int t = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;

    partial[t] = sum;
}

__global__ static void reduce_stage2_kernel(const double *partial1,
                                            double *partial2, int n) {
    int t = threadIdx.x;
    double sum = 0.0;
    for (int q = t; q < n; q += blockDim.x) sum += partial1[q];
    partial2[t] = sum;
}

/* Измерение времени GPU-ядра*/
#define RUN_KERNEL(g, kind, ...) do {                                       \
    if ((g)->profile) CUDA_CHECK(cudaEventRecord((g)->event_start, 0));    \
    __VA_ARGS__;                                                           \
    CUDA_CHECK(cudaGetLastError());                                        \
    (g)->timing.kernel_calls[(kind)]++;                                    \
    if ((g)->profile) {                                                    \
        CUDA_CHECK(cudaEventRecord((g)->event_stop, 0));                   \
        CUDA_CHECK(cudaEventSynchronize((g)->event_stop));                \
        float elapsed_ms = 0.0f;                                          \
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms,                        \
                    (g)->event_start, (g)->event_stop));                  \
        (g)->timing.kernel_s[(kind)] += (double)elapsed_ms * 1.e-3;        \
    }                                                                      \
} while (0)

static void copy_h2d(Problem *g, void *dst, const void *src, size_t bytes) {
    double t = MPI_Wtime();
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    g->timing.h2d_s += MPI_Wtime() - t;
}
static void copy_d2h(Problem *g, void *dst, const void *src, size_t bytes) {
    double t = MPI_Wtime();
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
    g->timing.d2h_s += MPI_Wtime() - t;
}

static void allreduce_sum(Problem *g, double local, double *global) {
    double t = MPI_Wtime();
    MPI_Allreduce(&local, global, 1, MPI_DOUBLE, MPI_SUM, g->comm);
    g->timing.mpi_reduce_s += MPI_Wtime() - t;
    g->timing.reduction_calls++;
}
static void sendrecv_double(Problem *g, const double *src, int nsrc,
                            int dst_rank, int send_tag, double *dst, int ndst,
                            int src_rank, int recv_tag) {
    double t = MPI_Wtime();
    MPI_Sendrecv((void *)src, nsrc, MPI_DOUBLE, dst_rank, send_tag,
                 dst, ndst, MPI_DOUBLE, src_rank, recv_tag,
                 g->comm, MPI_STATUS_IGNORE);
    g->timing.mpi_halo_s += MPI_Wtime() - t;
    g->timing.halo_calls++;
}

/*
 * Обмен halo GPU -> host буфер -> MPI_Sendrecv -> host -> GPU.
 */
static void exchange_halos(Problem *g, double *d_v) {
    if (g->left != MPI_PROC_NULL || g->right != MPI_PROC_NULL) {
        int blocks = (g->ny + 255) / 256;
        RUN_KERNEL(g, K_HALO,
            pack_columns_kernel<<<blocks, 256>>>(d_v, g->d_send_left,
                                                  g->d_send_right, g->nx, g->ny));
        if (g->left != MPI_PROC_NULL)
            copy_d2h(g, g->h_send_left, g->d_send_left,
                     (size_t)g->ny * sizeof(double));
        if (g->right != MPI_PROC_NULL)
            copy_d2h(g, g->h_send_right, g->d_send_right,
                     (size_t)g->ny * sizeof(double));

        sendrecv_double(g, g->h_send_left, g->ny, g->left, 10,
                        g->h_recv_right, g->ny, g->right, 10);
        sendrecv_double(g, g->h_send_right, g->ny, g->right, 11,
                        g->h_recv_left, g->ny, g->left, 11);

        if (g->left != MPI_PROC_NULL)
            copy_h2d(g, g->d_recv_left, g->h_recv_left,
                     (size_t)g->ny * sizeof(double));
        if (g->right != MPI_PROC_NULL)
            copy_h2d(g, g->d_recv_right, g->h_recv_right,
                     (size_t)g->ny * sizeof(double));
        RUN_KERNEL(g, K_HALO,
            unpack_columns_kernel<<<blocks, 256>>>(
                d_v, g->d_recv_left, g->d_recv_right, g->nx, g->ny,
                g->left != MPI_PROC_NULL, g->right != MPI_PROC_NULL));
    }

    if (g->bottom != MPI_PROC_NULL || g->top != MPI_PROC_NULL) {
        size_t row_bytes = (size_t)g->nx * sizeof(double);
        if (g->bottom != MPI_PROC_NULL)
            copy_d2h(g, g->h_send_bottom, d_v + at(g, 1, 1), row_bytes);
        if (g->top != MPI_PROC_NULL)
            copy_d2h(g, g->h_send_top, d_v + at(g, 1, g->ny), row_bytes);

        sendrecv_double(g, g->h_send_bottom, g->nx, g->bottom, 20,
                        g->h_recv_top, g->nx, g->top, 20);
        sendrecv_double(g, g->h_send_top, g->nx, g->top, 21,
                        g->h_recv_bottom, g->nx, g->bottom, 21);

        if (g->top != MPI_PROC_NULL)
            copy_h2d(g, d_v + at(g, 1, g->ny + 1), g->h_recv_top, row_bytes);
        if (g->bottom != MPI_PROC_NULL)
            copy_h2d(g, d_v + at(g, 1, 0), g->h_recv_bottom, row_bytes);
    }
}

static dim3 blocks_for_stencil(const Problem *g) { //Определение кол-ва блоков
    return dim3((unsigned int)((g->nx - 1) / STENCIL_BX + 1),
                (unsigned int)((g->ny - 1) / STENCIL_BY + 1), 1);
}

static void apply_A(Problem *g, double *d_v, double *d_Av) {
    exchange_halos(g, d_v);
    dim3 grid = blocks_for_stencil(g), block(STENCIL_BX, STENCIL_BY);
    RUN_KERNEL(g, K_APPLY,
        apply_A_kernel<<<grid, block>>>(d_v, g->d_diag, d_Av,
                                        g->nx, g->ny, g->sx, g->sy));
}

static double inner_or_energy(Problem *g, const double *a, const double *b,
                              const double *c, int mode) {
    // Сколько блоков по X нужно для всех nx полезных столбцов;
    int bx = (g->nx - 1) / REDUCE_THREADS + 1;

    if (bx > REDUCE_BLOCKS) bx = REDUCE_BLOCKS;

    // Число блоков по Y выбираем так, чтобы общее число блоков было <=128..
    int by = REDUCE_BLOCKS / bx;

    if (by > g->ny) by = g->ny;

    dim3 reduce_grid((unsigned int)bx, (unsigned int)by, 1);

    int partial_count = bx * by * REDUCE_THREADS;

    RUN_KERNEL(g, K_REDUCE,
        reduce_stage1_kernel<<<reduce_grid, REDUCE_THREADS>>>(
            a, b, c, g->d_partial1, g->nx, g->ny, mode));

    RUN_KERNEL(g, K_REDUCE,
        reduce_stage2_kernel<<<1, REDUCE_THREADS>>>(
            g->d_partial1, g->d_partial2, partial_count));

    copy_d2h(g, g->h_partial2, g->d_partial2,
             (size_t)REDUCE_THREADS * sizeof(double));
    double t = MPI_Wtime();
    double local_sum = 0.0;
    for (int k = 0; k < REDUCE_THREADS; ++k) local_sum += g->h_partial2[k];
    g->timing.cpu_reduce_s += MPI_Wtime() - t;

    double global_sum = 0.0;
    allreduce_sum(g, local_sum, &global_sum);
    double scaled_sum = g->hx * g->hy * global_sum;
    return mode == 1 ? -0.5 * scaled_sum : scaled_sum; //функциол иои скалярное произведение
}
static double inner(Problem *g, const double *a, const double *b) {
    return inner_or_energy(g, a, b, NULL, 0);
}
static double energy(Problem *g, const double *w, const double *r) {
    return inner_or_energy(g, g->d_b, r, w, 1);
}

static void choose_gpu(Problem *g) {
    MPI_Comm shared;//определение локального номера MPI на узле
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shared);
    MPI_Comm_rank(shared, &g->local_rank);
    MPI_Comm_size(shared, &g->local_processes);
    MPI_Comm_free(&shared);

    CUDA_CHECK(cudaGetDeviceCount(&g->gpu_count));//колво свобоных видеокарт
    if (g->gpu_count < 1) mpi_fail("No visible CUDA GPU. Use mpisubmit.pl --gpu");
    g->gpu_id = g->local_rank % g->gpu_count;
    CUDA_CHECK(cudaSetDevice(g->gpu_id));
    cudaDeviceProp prop; //структура с характеристиками
    CUDA_CHECK(cudaGetDeviceProperties(&prop, g->gpu_id));
    snprintf(g->gpu_name, sizeof(g->gpu_name), "%s", prop.name);
    CUDA_CHECK(cudaDeviceGetPCIBusId(g->gpu_bus, (int)sizeof(g->gpu_bus), g->gpu_id));//идентификатор физ утр-ва, чтобы различать для разных п-в MPI
    printf("GPU rank=%d local_rank=%d local_processes=%d visible=%d "
           "selected=%d bus=%s name=%s cc=%d.%d\n",
           g->rank, g->local_rank, g->local_processes, g->gpu_count,
           g->gpu_id, g->gpu_bus, g->gpu_name, prop.major, prop.minor);
    fflush(stdout);

    if (g->local_processes > g->gpu_count && g->rank == 0)
        fprintf(stderr, "NOTE: local MPI ranks exceed visible GPUs. "
                "The scheduler may restrict CUDA_VISIBLE_DEVICES individually; "
                "check distinct GPU bus IDs for 2-GPU experiments.\n");
}

static void initialize_problem(Problem *g, int M, int N, int processes,
                               const int dims[2]) {
    g->M = M;
    g->N = N;
    g->processes = processes;
    g->global_n = (M - 1) * (N - 1);
    g->dims[0] = dims[0];
    g->dims[1] = dims[1];
    int periods[2] = {0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, g->dims, periods, 0, &g->comm);//создание комм
    if (g->comm == MPI_COMM_NULL) mpi_fail("MPI_Cart_create returned MPI_COMM_NULL");
    MPI_Comm_rank(g->comm, &g->rank);
    MPI_Cart_coords(g->comm, g->rank, 2, g->coords);
    MPI_Cart_shift(g->comm, 1, 1, &g->left, &g->right);
    MPI_Cart_shift(g->comm, 0, 1, &g->bottom, &g->top);

    int sx0, sy0, cells_x, cells_y;
    split_cells(M, dims[1], g->coords[1], &sx0, &cells_x);
    split_cells(N, dims[0], g->coords[0], &sy0, &cells_y);
    g->first_i = sx0 + 1;
    g->first_j = sy0 + 1;
    int last_i = sx0 + cells_x < M ? sx0 + cells_x : M - 1;
    int last_j = sy0 + cells_y < N ? sy0 + cells_y : N - 1;
    g->nx = last_i - g->first_i + 1;
    g->ny = last_j - g->first_j + 1;
    if (g->nx <= 0 || g->ny <= 0) mpi_fail("Empty local domain");
    //описание расчетной обл
    g->x0 = -0.5;
    g->y0 = -0.5;
    g->hx = 4.0 / (double)M;
    g->hy = 4.0 / (double)N;
    g->sx = 1.0 / (g->hx * g->hx);
    g->sy = 1.0 / (g->hy * g->hy);
    double h = max2(g->hx, g->hy);
    g->eps = h * h;
    g->elements = (size_t)(g->nx + 2) * (size_t)(g->ny + 2);//c halo
    g->bytes = g->elements * sizeof(double);
    g->h_diag = (double *)checked_calloc(g->elements, sizeof(double));
    g->h_b = (double *)checked_calloc(g->elements, sizeof(double));

    double local_area = 0.0;
    for (int j = 1; j <= g->ny; ++j) {
        int gj = g->first_j + j - 1;
        double y = g->y0 + (double)gj * g->hy;
        for (int i = 1; i <= g->nx; ++i) {
            int gi = g->first_i + i - 1;
            double x = g->x0 + (double)gi * g->hx;
            size_t k = at(g, i, j);
            double s = cell_area(x - 0.5 * g->hx, x + 0.5 * g->hx,
                                 y - 0.5 * g->hy, y + 0.5 * g->hy);
            local_area += s;
            double fraction = s / (g->hx * g->hy);
            double q = max2(0.0, 1.0 - fraction) / (g->eps * g->eps);
            g->h_diag[k] = 2.0 * g->sx + 2.0 * g->sy + q;
            g->h_b[k] = fraction + q * v0(x, y);
            if (gi == 1)     g->h_b[k] += g->sx * v0(g->x0, y);
            if (gi == M - 1) g->h_b[k] += g->sx * v0(g->x0 + 4.0, y);
            if (gj == 1)     g->h_b[k] += g->sy * v0(x, g->y0);
            if (gj == N - 1) g->h_b[k] += g->sy * v0(x, g->y0 + 4.0);
        }
    }
    MPI_Allreduce(&local_area, &g->area, 1, MPI_DOUBLE, MPI_SUM, g->comm);
}

static void initialize_gpu_buffers(Problem *g) {
    size_t free_before = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_bytes));//кол-во пустых байтов и всего
    size_t estimate = 7 * g->bytes
        + (size_t)(REDUCE_PARTIALS + REDUCE_THREADS + 4 * g->ny) * sizeof(double);
    printf("MEM rank=%d local_unknowns=%lld gpu_estimate_MiB=%.2f "
           "gpu_free_MiB=%.2f gpu_total_MiB=%.2f\n",
           g->rank, (long long)g->nx * (long long)g->ny,
           (double)estimate / (1024.0 * 1024.0),
           (double)free_before / (1024.0 * 1024.0),
           (double)total_bytes / (1024.0 * 1024.0));
    fflush(stdout);
    if (estimate > free_before) mpi_fail("Estimated GPU memory exceeds free memory");

    CUDA_CHECK(cudaMalloc((void **)&g->d_diag, g->bytes));
    CUDA_CHECK(cudaMalloc((void **)&g->d_b, g->bytes));
    CUDA_CHECK(cudaMalloc((void **)&g->d_w, g->bytes));
    CUDA_CHECK(cudaMalloc((void **)&g->d_r, g->bytes));
    CUDA_CHECK(cudaMalloc((void **)&g->d_z, g->bytes));
    CUDA_CHECK(cudaMalloc((void **)&g->d_p, g->bytes));
    CUDA_CHECK(cudaMalloc((void **)&g->d_Ap, g->bytes));
    CUDA_CHECK(cudaMalloc((void **)&g->d_partial1,
                          (size_t)REDUCE_PARTIALS * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&g->d_partial2,
                          (size_t)REDUCE_THREADS * sizeof(double)));
    CUDA_CHECK(cudaMallocHost((void **)&g->h_partial2,//закрепленная память CPU
                              (size_t)REDUCE_THREADS * sizeof(double)));

    copy_h2d(g, g->d_diag, g->h_diag, g->bytes);
    copy_h2d(g, g->d_b, g->h_b, g->bytes);
    CUDA_CHECK(cudaMemset(g->d_w, 0, g->bytes));//обнуляем неизвестные
    CUDA_CHECK(cudaMemset(g->d_r, 0, g->bytes));
    CUDA_CHECK(cudaMemset(g->d_z, 0, g->bytes));
    CUDA_CHECK(cudaMemset(g->d_p, 0, g->bytes));
    CUDA_CHECK(cudaMemset(g->d_Ap, 0, g->bytes));

    if (g->left != MPI_PROC_NULL || g->right != MPI_PROC_NULL) {
        size_t nbytes = (size_t)g->ny * sizeof(double);
        CUDA_CHECK(cudaMalloc((void **)&g->d_send_left, nbytes));
        CUDA_CHECK(cudaMalloc((void **)&g->d_send_right, nbytes));
        CUDA_CHECK(cudaMalloc((void **)&g->d_recv_left, nbytes));
        CUDA_CHECK(cudaMalloc((void **)&g->d_recv_right, nbytes));
        CUDA_CHECK(cudaMallocHost((void **)&g->h_send_left, nbytes));
        CUDA_CHECK(cudaMallocHost((void **)&g->h_send_right, nbytes));
        CUDA_CHECK(cudaMallocHost((void **)&g->h_recv_left, nbytes));
        CUDA_CHECK(cudaMallocHost((void **)&g->h_recv_right, nbytes));
    }
    if (g->bottom != MPI_PROC_NULL || g->top != MPI_PROC_NULL) {
        size_t nbytes = (size_t)g->nx * sizeof(double);
        CUDA_CHECK(cudaMallocHost((void **)&g->h_send_bottom, nbytes));
        CUDA_CHECK(cudaMallocHost((void **)&g->h_send_top, nbytes));
        CUDA_CHECK(cudaMallocHost((void **)&g->h_recv_bottom, nbytes));
        CUDA_CHECK(cudaMallocHost((void **)&g->h_recv_top, nbytes));
    }
    if (g->profile) {
        CUDA_CHECK(cudaEventCreate(&g->event_start));
        CUDA_CHECK(cudaEventCreate(&g->event_stop));
    }
    CUDA_CHECK(cudaDeviceSynchronize());//синхронизация CPU и GPU
}

static Stats solve_pcg(Problem *g, double delta) {
    Stats s = {0, 0, 0, 0., 0., 0.};
    dim3 grid = blocks_for_stencil(g), block(STENCIL_BX, STENCIL_BY);
    double previous_energy = 0.0;

    MPI_Barrier(g->comm);
    double t0 = MPI_Wtime();
    double bnorm = sqrt(inner(g, g->d_b, g->d_b));

    RUN_KERNEL(g, K_INITIAL,
        initial_vectors_kernel<<<grid, block>>>(g->d_b, g->d_diag, g->d_r,
                                                 g->d_z, g->d_p, g->nx, g->ny));
    double rho = inner(g, g->d_r, g->d_z);

    for (int iter = 0; iter < g->global_n; ++iter) {
        apply_A(g, g->d_p, g->d_Ap);
        double denominator = inner(g, g->d_p, g->d_Ap);
        if (!(denominator > 0.0) || !isfinite(denominator) ||
            !(rho > 0.0) || !isfinite(rho)) {
            if (g->rank == 0) fprintf(stderr, "PCG breakdown at iteration %d\n", iter + 1);
            break;
        }
        double alpha = rho / denominator;

        double step = fabs(alpha) * sqrt(inner(g, g->d_p, g->d_p));
        RUN_KERNEL(g, K_UPDATE,
            update_w_r_z_kernel<<<grid, block>>>(g->d_w, g->d_r, g->d_z,
                g->d_p, g->d_Ap, g->d_diag, alpha, g->nx, g->ny));

        double J = energy(g, g->d_w, g->d_r);
        double allowance = 1.e-12 * max2(1.0, fabs(previous_energy));
        if (!isfinite(J) || J > previous_energy + allowance) {
            RUN_KERNEL(g, K_RESTART,
                rollback_kernel<<<grid, block>>>(g->d_w, g->d_r, g->d_z,
                    g->d_p, g->d_Ap, g->d_diag, alpha, g->nx, g->ny));
            rho = inner(g, g->d_r, g->d_z);
            ++s.restarts;
            if (s.restarts > 10) {
                if (g->rank == 0) fprintf(stderr, "Too many PCG restarts\n");
                break;
            }
            continue;
        }
        previous_energy = J;
        ++s.iterations;
        s.change_norm = step;
        if (step < delta) {
            s.converged = 1;
            break;
        }
        double new_rho = inner(g, g->d_r, g->d_z);
        if (!(new_rho > 0.0) || !isfinite(new_rho)) {
            if (g->rank == 0) fprintf(stderr, "PCG preconditioned residual breakdown\n");
            break;
        }
        double beta = new_rho / rho;
        RUN_KERNEL(g, K_DIRECTION,
            update_p_kernel<<<grid, block>>>(g->d_p, g->d_z,
                                              beta, g->nx, g->ny));
        rho = new_rho;
    }

    apply_A(g, g->d_w, g->d_Ap);
    RUN_KERNEL(g, K_RESIDUAL,
        residual_kernel<<<grid, block>>>(g->d_b, g->d_Ap,
                                         g->d_r, g->nx, g->ny));
    double residual = sqrt(inner(g, g->d_r, g->d_r));
    s.relative_residual = bnorm > 0.0 ? residual / bnorm : residual;
    (void)energy(g, g->d_w, g->d_r);
    CUDA_CHECK(cudaDeviceSynchronize());
    double local_elapsed = MPI_Wtime() - t0;
    MPI_Allreduce(&local_elapsed, &s.seconds, 1, MPI_DOUBLE, MPI_MAX, g->comm);
    return s;
}

static void report_timings(Problem *g, const Stats *s, double init_s) {
    double measurements[K_COUNT + 6], maxima[K_COUNT + 6];
    for (int k = 0; k < K_COUNT; ++k)
        measurements[k] = g->profile ? g->timing.kernel_s[k] : -1.0;
    measurements[K_COUNT + 0] = g->timing.h2d_s;
    measurements[K_COUNT + 1] = g->timing.d2h_s;
    measurements[K_COUNT + 2] = g->timing.mpi_halo_s;
    measurements[K_COUNT + 3] = g->timing.mpi_reduce_s;
    measurements[K_COUNT + 4] = g->timing.cpu_reduce_s;
    measurements[K_COUNT + 5] = init_s;
    MPI_Reduce(measurements, maxima, K_COUNT + 6, MPI_DOUBLE,
               MPI_MAX, 0, g->comm);
    long calls[K_COUNT + 2], max_calls[K_COUNT + 2];
    for (int k = 0; k < K_COUNT; ++k) calls[k] = g->timing.kernel_calls[k];
    calls[K_COUNT + 0] = g->timing.halo_calls;
    calls[K_COUNT + 1] = g->timing.reduction_calls;
    MPI_Reduce(calls, max_calls, K_COUNT + 2, MPI_LONG, MPI_MAX, 0, g->comm);
    if (g->rank == 0) {
        printf("TIMING profile=%d init_s=%.6f solve_s=%.6f "
               "H2D_s=%.6f D2H_s=%.6f MPI_halo_s=%.6f MPI_allreduce_s=%.6f "
               "CPU_final_sum_s=%.6f\n",
               g->profile, maxima[K_COUNT + 5], s->seconds,
               maxima[K_COUNT], maxima[K_COUNT + 1], maxima[K_COUNT + 2],
               maxima[K_COUNT + 3], maxima[K_COUNT + 4]);
        for (int k = 0; k < K_COUNT; ++k)
            printf("KERNEL name=%s calls=%ld gpu_s=%.9f\n",
                   kernel_names[k], max_calls[k], maxima[k]);
        printf("COMM halo_calls=%ld allreduce_calls=%ld\n",
               max_calls[K_COUNT], max_calls[K_COUNT + 1]);
        printf("TIMING_NOTE kernel_gpu_s=-1 means --fast; "
               "GPU event synchronization is enabled in profile mode. "
               "Component maxima are not necessarily additive.\n");
        fflush(stdout);
    }
}

static void destroy_problem(Problem *g) {
    if (g->profile) {
        CUDA_CHECK(cudaEventDestroy(g->event_start));
        CUDA_CHECK(cudaEventDestroy(g->event_stop));
    }
    cudaFree(g->d_diag);
    cudaFree(g->d_b);
    cudaFree(g->d_w);
    cudaFree(g->d_r);
    cudaFree(g->d_z);
    cudaFree(g->d_p);
    cudaFree(g->d_Ap);
    cudaFree(g->d_partial1);
    cudaFree(g->d_partial2);
    cudaFree(g->d_send_left);
    cudaFree(g->d_send_right);
    cudaFree(g->d_recv_left);
    cudaFree(g->d_recv_right);
    cudaFreeHost(g->h_partial2);
    cudaFreeHost(g->h_send_left);
    cudaFreeHost(g->h_send_right);
    cudaFreeHost(g->h_recv_left);
    cudaFreeHost(g->h_recv_right);
    cudaFreeHost(g->h_send_bottom);
    cudaFreeHost(g->h_send_top);
    cudaFreeHost(g->h_recv_bottom);
    cudaFreeHost(g->h_recv_top);
    free(g->h_diag);
    free(g->h_b);
    MPI_Comm_free(&g->comm);
}

int main(int argc, char **argv) {
    double t_pre_mpi = clock_seconds();
    MPI_Init(&argc, &argv);
    double mpi_init_s = clock_seconds() - t_pre_mpi;
    double init_begin = MPI_Wtime();
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    if (!(argc == 3 || (argc == 4 && strcmp(argv[3], "--fast") == 0))) {
        if (rank == 0)
            fprintf(stderr, "Usage: %s M N [--fast]\n"
                    "Default: detailed per-kernel profiling; --fast: benchmark without event synchronization\n",
                    argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int M = parse_int(argv[1]), N = parse_int(argv[2]);
    if (M < 2 || N < 2 || M > INT_MAX - 3 || N > INT_MAX - 3 ||
        (long long)(M - 1) * (N - 1) > INT_MAX) {
        if (rank == 0) fprintf(stderr, "Invalid grid size or too many unknowns\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int dims[2] = {0, 0};
    if (!choose_grid(M, N, processes, dims)) {
        if (rank == 0)
            fprintf(stderr, "Cannot split %dx%d into %d nearly square domains\n",
                    M, N, processes);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    Problem g = {};
    g.profile = (argc == 3);
    initialize_problem(&g, M, N, processes, dims);
    choose_gpu(&g);
    initialize_gpu_buffers(&g);
    double init_s = MPI_Wtime() - init_begin;

    Stats stats = solve_pcg(&g, 1.e-10);

    double center = 0.0;
    if (M % 2 == 0 && N % 2 == 0) {
        int gi = M / 2, gj = N / 2;
        if (gi >= g.first_i && gi < g.first_i + g.nx &&
            gj >= g.first_j && gj < g.first_j + g.ny) {
            size_t k = at(&g, gi - g.first_i + 1, gj - g.first_j + 1);
            copy_d2h(&g, &center, g.d_w + k, sizeof(double));
        }
    }
    double global_center = 0.0;
    MPI_Reduce(&center, &global_center, 1, MPI_DOUBLE, MPI_SUM, 0, g.comm);
    if (g.rank == 0) {
        printf("RESULT mode=mpi_cuda processes=%d gpu_ranks=%d "
               "px=%d py=%d M=%d N=%d iterations=%d "
               "time=%.9f converged=%d relative_residual=%.6e "
               "change_E=%.6e area=%.12g restarts=%d center=%.12g\n",
               processes, processes, dims[1], dims[0], M, N,
               stats.iterations, stats.seconds, stats.converged,
               stats.relative_residual, stats.change_norm,
               g.area, stats.restarts, global_center);
        printf("INIT rank0_mpi_init_s=%.6f\n", mpi_init_s);
        fflush(stdout);
    }
    report_timings(&g, &stats, init_s);

    double t_finish = clock_seconds();
    destroy_problem(&g);
    MPI_Finalize();
    double finish_s = clock_seconds() - t_finish;
    printf("FINALIZE rank=%d cleanup_and_MPI_Finalize_s=%.6f\n", rank, finish_s);
    if (rank == 0)
        printf("PROGRAM_TOTAL rank=0 wall_s=%.6f "
               "(includes_MPI_init_initialization_solve_cleanup_and_MPI_finalize)\n",
               clock_seconds() - t_pre_mpi);
    fflush(stdout);
    return stats.converged ? EXIT_SUCCESS : EXIT_FAILURE;
}
