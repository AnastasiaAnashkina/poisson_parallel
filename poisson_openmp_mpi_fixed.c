
#define _POSIX_C_SOURCE 200809L
#include <mpi.h>
#include <omp.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    MPI_Comm comm; //Коммуникатор
    MPI_Datatype column_type;
    int rank, processes, dims[2], coords[2];
    int left, right, bottom, top;
    int M, N, nx, ny, first_i, first_j, global_n;
    double x0, y0, hx, hy, sx, sy, eps, area;
    double *diag, *b;
} Problem;

typedef struct {
    int iterations, converged, restarts;
    double change_norm, relative_residual, seconds;
} Stats;

static double min2(double a, double b) { return a < b ? a : b; }
static double max2(double a, double b) { return a > b ? a : b; }

static void *checked_calloc(size_t count, size_t bytes) { //Выделение массива заданного размера
    if (bytes && count > SIZE_MAX / bytes) MPI_Abort(MPI_COMM_WORLD, 1);
    void *ptr = calloc(count, bytes);
    if (!ptr) {
        fprintf(stderr, "Out of memory\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return ptr;
}

static int parse_int(const char *s, int minimum) { //Чтение аргументов из командной строки 
    char *end;
    errno = 0;
    long n = strtol(s, &end, 10);
    if (!*s || *end || errno == ERANGE || n < minimum || n > INT_MAX) return -1;
    return (int)n;
}

static double v0(double x, double y) { return sin(x + y); } //Продолжение граничной функции

static double cell_area(double x_left, double x_right, //Вычисление площади пересечения ячейки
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

//Деление на домены для коммуникатора - сетка процессов
static int choose_grid(int M, int N, int processes, int dims[2]) {
    double best = HUGE_VAL; //max
    int found = 0;
    for (int px = 1; px <= processes; ++px) {
        if (processes % px) continue; //Проверка px*py = proc
        int py = processes / px;
        if (M / px < 2 || N / py < 2) continue; //проверка что домены содержат более 2 интервалов
        double xmin = (double)(M / px + 1);// мин допустимое число узлов в домене
        double xmax = (double)((M + px - 1) / px + 1);
        double ymin = (double)(N / py + 1);
        double ymax = (double)((N + py - 1) / py + 1);
        if (xmax > 2.0 * ymin || ymax > 2.0 * xmin) continue; // проверка соотношения сторон
        double score = max2(fabs(log(xmin / ymax)), fabs(log(xmax / ymin))); //Хотим получить домены приближенные к квадрату
        if (!found || score < best - 1.e-12) {
            best = score;
            dims[0] = py;
            dims[1] = px;
            found = 1;
        }
    }
    return found;
}

//выделение интервалов под каждый домен
static void split_cells(int count, int parts, int pos, int *start, int *length) {
    int base = count / parts;
    int remainder = count % parts;
    *start = pos * base + (pos < remainder ? pos : remainder);
    *length = base + (pos < remainder);
}
// i = 1...nx, j = 1...ny, halo - 0, nx+1, ny1
static size_t at(const Problem *g, int i, int j) { //двумерный массив -> одномерный 
    return (size_t)j * (size_t)(g->nx + 2) + (size_t)i;
}

static size_t vector_length(const Problem *g) { //длина вектора при новой индексации
    return (size_t)(g->nx + 2) * (size_t)(g->ny + 2);
}

static void init_problem(Problem *g, int M, int N, int processes,
                         int dims[2]) {
    g->M = M;
    g->N = N;
    g->processes = processes;
    g->global_n = (M - 1) * (N - 1);//кол-во неизвестных
    g->dims[0] = dims[0];
    g->dims[1] = dims[1];
    int periods[2] = {0, 0}; //непериодические границы доменов
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &g->comm); //двумерный коммуникатор
    MPI_Comm_rank(g->comm, &g->rank);//номер процесса вновом комм
    MPI_Cart_coords(g->comm, g->rank, 2, g->coords); //координаты процесса Y X
    MPI_Cart_shift(g->comm, 1, 1, &g->left, &g->right); //номера соседей по оси X
    MPI_Cart_shift(g->comm, 0, 1, &g->bottom, &g->top);//номера соседей по оси Y

    int sx0, sy0, cells_x, cells_y;
    split_cells(M, dims[1], g->coords[1], &sx0, &cells_x);
    split_cells(N, dims[0], g->coords[0], &sy0, &cells_y);
    g->first_i = sx0 + 1; //первый внутренний узел домена
    g->first_j = sy0 + 1;
    int last_i = (sx0 + cells_x < M ? sx0 + cells_x : M - 1);
    int last_j = (sy0 + cells_y < N ? sy0 + cells_y : N - 1);
    g->nx = last_i - g->first_i + 1; //ЧИсло внутренних узлов домена
    g->ny = last_j - g->first_j + 1;

    g->x0 = -0.5;
    g->y0 = -0.5;
    g->hx = 4.0 / M;
    g->hy = 4.0 / N;
    g->sx = 1.0 / (g->hx * g->hx);
    g->sy = 1.0 / (g->hy * g->hy);
    double h = max2(g->hx, g->hy);
    g->eps = h * h;// Параметр для Q

    g->diag = checked_calloc(vector_length(g), sizeof(double));//локальный A
    g->b = checked_calloc(vector_length(g), sizeof(double));//локальный B
    double local_area = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:local_area)
    for (int j = 1; j <= g->ny; ++j) {//локальный индекс строки
        int gj = g->first_j + j - 1;//глобальный индекс сетки
        double y = g->y0 + gj * g->hy;
        for (int i = 1; i <= g->nx; ++i) {
            int gi = g->first_i + i - 1;
            double x = g->x0 + gi * g->hx;
            size_t k = at(g, i, j);//индекс в локальных массивах (одномерн)
            double s = cell_area(x - 0.5 * g->hx, x + 0.5 * g->hx,
                                 y - 0.5 * g->hy, y + 0.5 * g->hy);
            local_area += s;
            double fraction = s / (g->hx * g->hy);//доля площади ячейки
            double q = max2(0.0, 1.0 - fraction) / (g->eps * g->eps);
            g->diag[k] = 2.0 * g->sx + 2.0 * g->sy + q;
            g->b[k] = fraction + q * v0(x, y);
            if (gi == 1)     g->b[k] += g->sx * v0(g->x0, y);
            if (gi == M - 1) g->b[k] += g->sx * v0(g->x0 + 4.0, y);
            if (gj == 1)     g->b[k] += g->sy * v0(x, g->y0);
            if (gj == N - 1) g->b[k] += g->sy * v0(x, g->y0 + 4.0);
        }
    }
    MPI_Allreduce(&local_area, &g->area, 1, MPI_DOUBLE, MPI_SUM, g->comm); //глобальная площадь

    MPI_Type_vector(g->ny, 1, g->nx + 2, MPI_DOUBLE, &g->column_type);//для отправки столбцов
    MPI_Type_commit(&g->column_type);
}

static void exchange_halos(const Problem *g, double *v) { //обмен граничными значениями
    MPI_Sendrecv(&v[at(g, 1, 1)], 1, g->column_type, g->left, 10,//отправляем левому получаем правый
                 &v[at(g, g->nx + 1, 1)], 1, g->column_type, g->right, 10,
                 g->comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&v[at(g, g->nx, 1)], 1, g->column_type, g->right, 11,
                 &v[at(g, 0, 1)], 1, g->column_type, g->left, 11,
                 g->comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&v[at(g, 1, 1)], g->nx, MPI_DOUBLE, g->bottom, 20,
                 &v[at(g, 1, g->ny + 1)], g->nx, MPI_DOUBLE, g->top, 20,
                 g->comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&v[at(g, 1, g->ny)], g->nx, MPI_DOUBLE, g->top, 21,
                 &v[at(g, 1, 0)], g->nx, MPI_DOUBLE, g->bottom, 21,
                 g->comm, MPI_STATUS_IGNORE);
}

static void apply_A(const Problem *g, double *v, double *Av) {//Av
    exchange_halos(g, v);
    #pragma omp parallel for schedule(static)
    for (int j = 1; j <= g->ny; ++j) {
        for (int i = 1; i <= g->nx; ++i) {
            size_t k = at(g, i, j);
            double value = g->diag[k] * v[k];
            value -= g->sx * v[at(g, i - 1, j)];
            value -= g->sx * v[at(g, i + 1, j)];
            value -= g->sy * v[at(g, i, j - 1)];
            value -= g->sy * v[at(g, i, j + 1)];
            Av[k] = value;
        }
    }
}

static double inner(const Problem *g, const double *a, const double *b) { //(a, b)
    double local_sum = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:local_sum)
    for (int j = 1; j <= g->ny; ++j)
        for (int i = 1; i <= g->nx; ++i) {
            size_t k = at(g, i, j);
            local_sum += a[k] * b[k];
        }
    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, g->comm);//складываем локальные суммы
    return g->hx * g->hy * global_sum;
}

static double energy(const Problem *g, const double *w, const double *r) {
    double local_sum = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:local_sum)
    for (int j = 1; j <= g->ny; ++j)
        for (int i = 1; i <= g->nx; ++i) {
            size_t k = at(g, i, j);
            local_sum += (g->b[k] + r[k]) * w[k];
        }
    double global_sum = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, g->comm);//Для всех процессов одинаковое J
    return -0.5 * g->hx * g->hy * global_sum;
}

static Stats solve_pcg(const Problem *g, double delta, double *w) {
    size_t count = vector_length(g);
    double *r = checked_calloc(count, sizeof(double));//r = b - Av
    double *z = checked_calloc(count, sizeof(double));//z = D^{-1} r
    double *p = checked_calloc(count, sizeof(double));
    double *Ap = checked_calloc(count, sizeof(double));
    Stats s = {0};
    double previous_energy = 0.0;
    double bnorm = sqrt(inner(g, g->b, g->b));

    MPI_Barrier(g->comm);//Синхронизация процессов
    double t0 = MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for (int j = 1; j <= g->ny; ++j)
        for (int i = 1; i <= g->nx; ++i) {
            size_t k = at(g, i, j);
            r[k] = g->b[k];
            z[k] = r[k] / g->diag[k];
            p[k] = z[k];
        }
    double rho = inner(g, r, z);

    for (int iter = 0; iter < g->global_n; ++iter) {
        apply_A(g, p, Ap);
        double denominator = inner(g, p, Ap);//часть alpha
        if (!(denominator > 0.0) || !isfinite(denominator) ||
            !(rho > 0.0) || !isfinite(rho)) {
            if (g->rank == 0) fprintf(stderr, "PCG breakdown at iteration %d\n", iter + 1);
            break;
        }
        double alpha = rho / denominator;
        double step = fabs(alpha) * sqrt(inner(g, p, p));//крит-й остановки

        #pragma omp parallel for schedule(static)
        for (int j = 1; j <= g->ny; ++j)
            for (int i = 1; i <= g->nx; ++i) {
                size_t k = at(g, i, j);
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
            }

        double J = energy(g, w, r);
        double allowance = 1.e-12 * max2(1.0, fabs(previous_energy));
        if (!isfinite(J) || J > previous_energy + allowance) {//проверка J + откат
            #pragma omp parallel for schedule(static)
            for (int j = 1; j <= g->ny; ++j)
                for (int i = 1; i <= g->nx; ++i) {
                    size_t k = at(g, i, j);
                    w[k] -= alpha * p[k];
                    r[k] += alpha * Ap[k];
                    z[k] = r[k] / g->diag[k];
                    p[k] = z[k];
                }
            rho = inner(g, r, z);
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
            break;//ура ура 
        }

        #pragma omp parallel for schedule(static)
        for (int j = 1; j <= g->ny; ++j)
            for (int i = 1; i <= g->nx; ++i) {
                size_t k = at(g, i, j);
                z[k] = r[k] / g->diag[k];
            }
        double new_rho = inner(g, r, z);
        if (!(new_rho > 0.0) || !isfinite(new_rho)) {
            if (g->rank == 0) fprintf(stderr, "PCG preconditioned residual breakdown\n");
            break;
        }
        double beta = new_rho / rho;
        #pragma omp parallel for schedule(static)
        for (int j = 1; j <= g->ny; ++j)
            for (int i = 1; i <= g->nx; ++i) {
                size_t k = at(g, i, j);
                p[k] = z[k] + beta * p[k];
            }
        rho = new_rho;
    }

    apply_A(g, w, Ap);//вычисление конечной невязки 
    #pragma omp parallel for schedule(static)
    for (int j = 1; j <= g->ny; ++j)
        for (int i = 1; i <= g->nx; ++i) {
            size_t k = at(g, i, j);
            r[k] = g->b[k] - Ap[k];
        }
    double residual = sqrt(inner(g, r, r));
    s.relative_residual = bnorm > 0.0 ? residual / bnorm : residual;
    (void)energy(g, w, r);

    double elapsed = MPI_Wtime() - t0;
    MPI_Allreduce(&elapsed, &s.seconds, 1, MPI_DOUBLE, MPI_MAX, g->comm);//Максимальное среди пройессов время
    free(r);
    free(z);
    free(p);
    free(Ap);
    return s;
}

static void free_problem(Problem *g) {
    MPI_Type_free(&g->column_type);
    free(g->diag);
    free(g->b);
    MPI_Comm_free(&g->comm);
}

/* Fix GNU OpenMP binding observed on Polus. The process restarts itself
   once, before MPI initialization, so OpenMP sees OMP_PROC_BIND=FALSE. */
static void disable_openmp_binding_before_init(char **argv) {
    const char *binding = getenv("OMP_PROC_BIND");
    if (binding != NULL && strcmp(binding, "FALSE") == 0) return;

    if (setenv("OMP_PROC_BIND", "FALSE", 1) != 0) {
        perror("setenv(OMP_PROC_BIND)");
        exit(EXIT_FAILURE);
    }
    execv("/proc/self/exe", argv);
    perror("execv(/proc/self/exe)");
    exit(EXIT_FAILURE);
}

int main(int argc, char **argv) {
    disable_openmp_binding_before_init(argv);

    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    if (rank == 0) {
        printf("CONFIG OMP_PROC_BIND=%s OMP_NUM_THREADS=%s\n",
               getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "unset",
               getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "unset");
        fflush(stdout);
    }
    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) fprintf(stderr, "MPI does not support MPI_THREAD_FUNNELED\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    if (argc != 4) {
        if (rank == 0) fprintf(stderr, "Usage: %s THREADS M N\n", argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int threads = parse_int(argv[1], 1);
    int M = parse_int(argv[2], 2);
    int N = parse_int(argv[3], 2);
    if (threads < 1) {
        if (rank == 0) fprintf(stderr, "Invalid thread count\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    int actual_threads = 0;
    #pragma omp parallel shared(actual_threads)
    {
        #pragma omp single
        actual_threads = omp_get_num_threads();
    }
    if (M < 2 || N < 2 || (long long)(M - 1) * (N - 1) > INT_MAX) {
        if (rank == 0) fprintf(stderr, "Invalid grid size\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int dims[2];
    if (!choose_grid(M, N, processes, dims)) {
        if (rank == 0) fprintf(stderr,
            "Cannot split this grid among %d processes with aspect in [0.5, 2]\n",
            processes);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    Problem g = {0};
    init_problem(&g, M, N, processes, dims);
    double *w = checked_calloc(vector_length(&g), sizeof(double));
    Stats s = solve_pcg(&g, 1.e-10, w);

    double center = 0.0;//значение <>0 только в одной ячейке
    if (M % 2 == 0 && N % 2 == 0) {
        int gi = M / 2, gj = N / 2;
        if (gi >= g.first_i && gi < g.first_i + g.nx &&
            gj >= g.first_j && gj < g.first_j + g.ny)
            center = w[at(&g, gi - g.first_i + 1, gj - g.first_j + 1)];
    }
    double global_center = 0.0;
    MPI_Reduce(&center, &global_center, 1, MPI_DOUBLE, MPI_SUM, 0, g.comm);//сообщаем значение п-су 0

    if (g.rank == 0) {
        printf("RESULT mode=hybrid processes=%d threads=%d actual_threads=%d workers_requested=%lld px=%d py=%d M=%d N=%d "
               "iterations=%d time=%.9f converged=%d "
               "relative_residual=%.6e change_E=%.6e "
               "area=%.12g restarts=%d center=%.12g\n",
               processes, threads, actual_threads, (long long)processes * threads,
               dims[1], dims[0], M, N, s.iterations, s.seconds,
               s.converged, s.relative_residual, s.change_norm,
               g.area, s.restarts, global_center);
        fflush(stdout);
    }
    free(w);
    free_problem(&g);
    MPI_Finalize();
    return s.converged ? EXIT_SUCCESS : EXIT_FAILURE;
}
