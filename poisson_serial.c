#define _POSIX_C_SOURCE 199309L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <time.h>
#include <errno.h>
#include <string.h>   // strcmp: распознавание параметра --profile

typedef struct {
    int M, N, nx, ny, n;
    double x0, y0, x1, y1, hx, hy, sx, sy, eps;
    double *q;
    double *diag;
    double *b;
    double area_sum;
} Problem;

/* Времена отдельных вычислительных циклов собираются только с --profile.
   Для итоговых графиков ускорения используем обычный запуск M N. */
typedef struct {
    double apply_A_s, inner_s, energy_s;
    double init_vectors_s, update_wr_s, update_z_s, update_p_s;
    double rollback_s, residual_update_s;
    long apply_A_calls, inner_calls, energy_calls;
} SerialProfile;

static SerialProfile profile_data = {0};
static int detailed_profile = 0;

/* Измерение времени монотонными часами CPU (не зависит от изменения даты). */
static double monotonic_time(void);

typedef struct {
    int iterations;
    int converged;
    int restarts;
    double change_norm;
    double residual_norm;
    double relative_residual;
    double energy;
    double seconds;
} Stats;

static double min2(double a, double b) { return a < b ? a : b; }
static double max2(double a, double b) { return a > b ? a : b; }

static void *checked_calloc(size_t count, size_t size) {
    void *p = calloc(count, size);
    if (p == NULL) {
        fprintf(stderr, "Out of memory\n");
        exit(EXIT_FAILURE);
    }
    return p;
}

static double v0(double x, double y) {
    return sin(x + y);
}

static double cell_area(double x_left, double x_right,
                        double y_bottom, double y_top) {
    const double xl = max2(x_left, 0.0);
    const double xr = min2(x_right, 3.0);
    const double yl = max2(y_bottom, 0.0);
    const double yr = min2(y_top, 3.0);
    if (xl >= xr || yl >= yr) return 0.0;

    const double x_full = (9.0 - yr) / 3.0;

    const double x_empty = (9.0 - yl) / 3.0;
    const double full_width = max2(0.0, min2(xr, x_full) - xl);
    double area = full_width * (yr - yl);

    const double a = max2(xl, x_full);
    const double b = min2(xr, x_empty);
    if (b > a) {

        area += (b - a) * (9.0 - yl - 1.5 * (a + b));
    }
    return max2(0.0, min2(area, (x_right-x_left)*(y_top-y_bottom)));
}

/* Это последовательная инициализация: все узлы проходят один CPU-поток.
   Коэффициенты и площадь считаются по тем же формулам, что в OpenMP. */
static void init_problem(Problem *g, int M, int N) {
    g->M = M; g->N = N;
    g->nx = M - 1; g->ny = N - 1;
    g->n = g->nx * g->ny;
    g->x0 = -0.5; g->x1 = 3.5;
    g->y0 = -0.5; g->y1 = 3.5;
    g->hx = (g->x1 - g->x0) / M;
    g->hy = (g->y1 - g->y0) / N;
    const double h = max2(g->hx, g->hy);
    g->eps = h * h;
    g->sx = 1.0 / (g->hx * g->hx);
    g->sy = 1.0 / (g->hy * g->hy);
    g->q = checked_calloc((size_t)g->n, sizeof(double));
    g->diag = checked_calloc((size_t)g->n, sizeof(double));
    g->b = checked_calloc((size_t)g->n, sizeof(double));
    g->area_sum = 0.0;

    for (int j = 1; j < N; ++j) {
        const double y = g->y0 + j * g->hy;
        for (int i = 1; i < M; ++i) {
            const double x = g->x0 + i * g->hx;
            const int k = (j - 1) * g->nx + (i - 1);
            const double s = cell_area(x - 0.5*g->hx, x + 0.5*g->hx,
                                       y - 0.5*g->hy, y + 0.5*g->hy);
            g->area_sum += s;
            const double fraction = s / (g->hx * g->hy);
            const double outside = max2(0.0, 1.0 - fraction);

            g->q[k] = outside / (g->eps * g->eps);
            g->diag[k] = 2.0*g->sx + 2.0*g->sy + g->q[k];
            g->b[k] = fraction + g->q[k]*v0(x,y);

            if (i == 1)   g->b[k] += g->sx*v0(g->x0, y);
            if (i == M-1) g->b[k] += g->sx*v0(g->x1, y);
            if (j == 1)   g->b[k] += g->sy*v0(x, g->y0);
            if (j == N-1) g->b[k] += g->sy*v0(x, g->y1);
        }
    }
}

static void free_problem(Problem *g) {
    free(g->q);
    free(g->diag);
    free(g->b);
}

/* Матрично-векторное произведение без хранения полной матрицы A:
   используем диагональ и четырёх соседей (пятиточечный шаблон).
   Никаких параллельных потоков здесь нет. */
static void apply_A(const Problem *g, const double *p, double *Ap) {
    double t0 = detailed_profile ? monotonic_time() : 0.0;
    for (int j = 1; j < g->N; ++j) {
        for (int i = 1; i < g->M; ++i) {
            const int k = (j - 1)*g->nx + (i - 1);
            double value = g->diag[k] * p[k];
            if (i > 1)       value -= g->sx * p[k-1];
            if (i < g->M-1)  value -= g->sx * p[k+1];
            if (j > 1)       value -= g->sy * p[k-g->nx];
            if (j < g->N-1)  value -= g->sy * p[k+g->nx];
            Ap[k] = value;
        }
    }
    if (detailed_profile) {
        profile_data.apply_A_s += monotonic_time() - t0;
        profile_data.apply_A_calls++;
    }
}

/* Скалярное произведение: обычная сумма в одном потоке CPU. */
static double inner(const Problem *g, const double *a, const double *b) {
    double t0 = detailed_profile ? monotonic_time() : 0.0;
    double sum = 0.0;
    for (int k = 0; k < g->n; ++k) sum += a[k] * b[k];
    if (detailed_profile) {
        profile_data.inner_s += monotonic_time() - t0;
        profile_data.inner_calls++;
    }
    return g->hx*g->hy*sum;
}

/* Квадратичный функционал для контроля монотонности метода PCG. */
static double energy(const Problem *g, const double *w, const double *r) {
    double t0 = detailed_profile ? monotonic_time() : 0.0;
    double sum = 0.0;
    for (int k = 0; k < g->n; ++k)
        sum += (g->b[k] + r[k]) * w[k];
    if (detailed_profile) {
        profile_data.energy_s += monotonic_time() - t0;
        profile_data.energy_calls++;
    }
    return -0.5*g->hx*g->hy*sum;
}

static double monotonic_time(void) {
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }

    return ts.tv_sec + ts.tv_nsec * 1.e-9;
}

static Stats solve_pcg(const Problem *g, double delta, double *w) {
    double *r  = checked_calloc((size_t)g->n, sizeof(double));
    double *z  = checked_calloc((size_t)g->n, sizeof(double));
    double *p  = checked_calloc((size_t)g->n, sizeof(double));
    double *Ap = checked_calloc((size_t)g->n, sizeof(double));
    Stats s = {0};
    double previous_energy = 0.0;
    /* Начинаем замер до bnorm, как в версии OpenMP.
       Предварительное выделение четырёх временных массивов не входит в solve time
       ни у исходного OpenMP-кода, ни здесь. */
    double t0 = monotonic_time();
    const double bnorm = sqrt(inner(g, g->b, g->b));

    double section_t0 = detailed_profile ? monotonic_time() : 0.0;
    for (int k = 0; k < g->n; ++k) {
        r[k] = g->b[k];
        z[k] = r[k]/g->diag[k];
        p[k] = z[k];
    }
    if (detailed_profile) profile_data.init_vectors_s += monotonic_time()-section_t0;
    double rho = inner(g, r, z);

    for (int iter = 0; iter < g->n; ++iter) {
        apply_A(g, p, Ap);
        const double denominator = inner(g, p, Ap);
        if (!(denominator > 0.0) || !isfinite(denominator) ||
            !(rho > 0.0) || !isfinite(rho)) {
            fprintf(stderr, "PCG numerical breakdown at iteration %d\n", iter+1);
            break;
        }
        const double alpha = rho / denominator;
        const double step = fabs(alpha)*sqrt(inner(g, p, p));

        section_t0 = detailed_profile ? monotonic_time() : 0.0;
        /* Обновление решения и невязки одним последовательным циклом. */
        for (int k = 0; k < g->n; ++k) {
            w[k] += alpha*p[k];
            r[k] -= alpha*Ap[k];
        }
        if (detailed_profile) profile_data.update_wr_s += monotonic_time()-section_t0;
        const double J = energy(g, w, r);

        const double allowance = 1.0e-12*max2(1.0, fabs(previous_energy));
        if (!isfinite(J) || J > previous_energy + allowance) {
            section_t0 = detailed_profile ? monotonic_time() : 0.0;
            /* Откат и восстановление направления при росте функционала. */
            for (int k = 0; k < g->n; ++k) {
                w[k] -= alpha*p[k];
                r[k] += alpha*Ap[k];
                z[k] = r[k]/g->diag[k];
                p[k] = z[k];
            }
            if (detailed_profile) profile_data.rollback_s += monotonic_time()-section_t0;
            rho = inner(g, r, z);
            ++s.restarts;
            if (s.restarts > 10) {
                fprintf(stderr, "Too many PCG restarts\n");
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

        section_t0 = detailed_profile ? monotonic_time() : 0.0;
        for (int k = 0; k < g->n; ++k)
            z[k] = r[k]/g->diag[k];
        if (detailed_profile) profile_data.update_z_s += monotonic_time()-section_t0;
        const double new_rho = inner(g, r, z);
        if (!(new_rho > 0.0) || !isfinite(new_rho)) {
            fprintf(stderr, "PCG preconditioned residual breakdown\n");
            break;
        }
        const double beta = new_rho/rho;
        section_t0 = detailed_profile ? monotonic_time() : 0.0;
        for (int k = 0; k < g->n; ++k)
            p[k] = z[k] + beta*p[k];
        if (detailed_profile) profile_data.update_p_s += monotonic_time()-section_t0;
        rho = new_rho;
    }

    apply_A(g, w, Ap);
    section_t0 = detailed_profile ? monotonic_time() : 0.0;
    for (int k = 0; k < g->n; ++k) r[k] = g->b[k] - Ap[k];
    if (detailed_profile) profile_data.residual_update_s += monotonic_time()-section_t0;
    s.residual_norm = sqrt(inner(g, r, r));
    s.relative_residual = bnorm > 0.0 ? s.residual_norm/bnorm : s.residual_norm;
    s.energy = energy(g, w, r);
    s.seconds = monotonic_time() - t0;
    free(r); free(z); free(p); free(Ap);
    return s;
}

static int parse_positive_int(const char *text, const char *name) {
    char *end = NULL;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (text[0] == '\0' || *end != '\0' || errno == ERANGE ||
        value < 1 || value > INT_MAX) {
        fprintf(stderr, "Invalid %s: %s\n", name, text);
        exit(EXIT_FAILURE);
    }
    return (int)value;
}

/* Последовательная программа: M и N задают число интервалов.
   Обычный режим: ./poisson_serial_compare 80 80
   Подробные замеры: ./poisson_serial_compare 80 80 --profile
   Без --profile измерение максимально близко к OpenMP-версии. */
int main(int argc, char **argv) {
    if (argc != 3 && !(argc == 4 && strcmp(argv[3], "--profile") == 0)) {
        fprintf(stderr, "Usage: %s M N [--profile]\n", argv[0]);
        return EXIT_FAILURE;
    }

    const int M = parse_positive_int(argv[1], "M");
    const int N = parse_positive_int(argv[2], "N");
    if (M < 2 || N < 2 ||
        (long long)(M - 1) * (N - 1) > INT_MAX) {
        fprintf(stderr, "Invalid grid size\n");
        return EXIT_FAILURE;
    }

    detailed_profile = (argc == 4);
    const double program_t0 = monotonic_time();
    const double delta = 1.e-10;
    Problem g = {0};
    const double init_t0 = monotonic_time();
    init_problem(&g, M, N);
    double *w = checked_calloc((size_t)g.n, sizeof(double));
    const double init_s = monotonic_time() - init_t0;

    const Stats s = solve_pcg(&g, delta, w);

    /* Значение в узле, ближайшем к центру прямоугольника (1.5,1.5).
       Для чётных M,N это в точности тот же узел, что в MPI+CUDA. */
    int ic = (int)lround((1.5 - g.x0) / g.hx);
    int jc = (int)lround((1.5 - g.y0) / g.hy);
    if (ic < 1) ic = 1;
    if (jc < 1) jc = 1;
    if (ic > M - 1) ic = M - 1;
    if (jc > N - 1) jc = N - 1;
    const double center = w[(size_t)(jc - 1)*g.nx+(ic - 1)];

    printf("RESULT mode=serial M=%d N=%d iterations=%d time=%.9f "
           "converged=%d relative_residual=%.6e change_E=%.6e "
           "area=%.12g restarts=%d center=%.12g\n",
           M, N, s.iterations, s.seconds, s.converged,
           s.relative_residual, s.change_norm, g.area_sum, s.restarts, center);

    printf("TIMING profile=%d init_s=%.9f solve_s=%.9f\n",
           detailed_profile, init_s, s.seconds);
    if (detailed_profile) {
        printf("CYCLE name=apply_A calls=%ld cpu_s=%.9f\n",
               profile_data.apply_A_calls, profile_data.apply_A_s);
        printf("CYCLE name=inner calls=%ld cpu_s=%.9f\n",
               profile_data.inner_calls, profile_data.inner_s);
        printf("CYCLE name=energy calls=%ld cpu_s=%.9f\n",
               profile_data.energy_calls, profile_data.energy_s);
        printf("CYCLE name=init_vectors cpu_s=%.9f\n", profile_data.init_vectors_s);
        printf("CYCLE name=update_w_r cpu_s=%.9f\n", profile_data.update_wr_s);
        printf("CYCLE name=update_z cpu_s=%.9f\n", profile_data.update_z_s);
        printf("CYCLE name=update_p cpu_s=%.9f\n", profile_data.update_p_s);
        printf("CYCLE name=rollback cpu_s=%.9f\n", profile_data.rollback_s);
        printf("CYCLE name=residual_update cpu_s=%.9f\n", profile_data.residual_update_s);
    }

    const double cleanup_t0 = monotonic_time();
    free(w);
    free_problem(&g);
    const double cleanup_s = monotonic_time() - cleanup_t0;
    printf("FINALIZE cleanup_s=%.9f\n", cleanup_s);
    printf("PROGRAM_TOTAL wall_s=%.9f\n", monotonic_time() - program_t0);
    return s.converged ? EXIT_SUCCESS : EXIT_FAILURE;
}
