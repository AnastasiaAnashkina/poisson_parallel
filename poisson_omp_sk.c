#include <math.h>      // sin, sqrt, fabs, isfinite
#include <omp.h>       // omp_set_num_threads, omp_get_wtime и др.
#include <stdio.h>     // printf, fprintf: вывод в stdout/stderr
#include <stdlib.h>    // calloc, free, strtol, exit
#include <limits.h>    // INT_MAX

typedef struct {
    int M, N, nx, ny, n;          // Число интервалов, внутренних узлов и неизвестных
    double x0, y0, x1, y1;       // Границы прямоугольника
    double hx, hy, sx, sy, eps;  // Шаги, 1/hx^2, 1/hy^2, eps=h^2
    double *q, *diag, *b;        // Коэффициент Q, диагональ A и правая часть B
    double area_sum;             // Контроль суммы площадей ячеек внутри трапеции
} Problem;

typedef struct {
    int iterations, converged, restarts;
    double change_norm, residual_norm, relative_residual, energy, seconds;
} Stats;

static double min2(double a, double b) { return a < b ? a : b; }
static double max2(double a, double b) { return a > b ? a : b; }

static void *checked_calloc(size_t count, size_t size) {
    void *ptr = calloc(count, size);  // Выделяем массив, сразу заполненный нулями
    if (ptr == NULL) {
        fprintf(stderr, "Недостаточно памяти\n");
        exit(EXIT_FAILURE);
    }
    return ptr;
}

static double v0(double x, double y) {
    return sin(x + y);             // Продолжение граничного условия во весь прямоугольник
}

/* Точная площадь пересечения ячейки с трапецией 0<=x, 0<=y<=3, 3x+y<=9. */
static double cell_area(double x_left, double x_right,
                        double y_bottom, double y_top) {
    const double xl = max2(x_left, 0.0);
    const double xr = min2(x_right, 3.0);
    const double yl = max2(y_bottom, 0.0);
    const double yr = min2(y_top, 3.0);
    if (xl >= xr || yl >= yr) return 0.0;
    const double x_full  = (9.0 - yr) / 3.0;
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

static void init_problem(Problem *g, int M, int N) {
    g->M = M; g->N = N;
    g->nx = M - 1; g->ny = N - 1;
    g->n = g->nx * g->ny;
    g->x0 = -0.5; g->x1 = 3.5;
    g->y0 = -0.5; g->y1 = 3.5;
    g->hx = (g->x1 - g->x0) / M;
    g->hy = (g->y1 - g->y0) / N;
    const double h = max2(g->hx, g->hy);
    g->eps = h*h;                
    g->sx = 1.0/(g->hx*g->hx);
    g->sy = 1.0/(g->hy*g->hy);
    g->q    = checked_calloc((size_t)g->n, sizeof(double));
    g->diag = checked_calloc((size_t)g->n, sizeof(double));
    g->b    = checked_calloc((size_t)g->n, sizeof(double));
    double area_sum = 0.0;

    // reduction(+:area_sum): каждый поток накапливает свою сумму;
    // в конце OpenMP безопасно объединяет частичные суммы.
    // schedule(static): потоки получают заранее выделенные части цикла.
    // default(none): явно задаём совместный доступ к g, M, N.
    #pragma omp parallel for schedule(static) reduction(+:area_sum) default(none) shared(g, M, N)
    for (int j = 1; j < N; ++j) {
        const double y = g->y0 + j*g->hy;
        for (int i = 1; i < M; ++i) {
            const double x = g->x0 + i*g->hx;
            const int k = (j-1)*g->nx + (i-1);
            const double s = cell_area(x-0.5*g->hx, x+0.5*g->hx,
                                       y-0.5*g->hy, y+0.5*g->hy);
            area_sum += s;      // Без reduction был бы конфликт потоков!
            const double fraction = s/(g->hx*g->hy);
            const double outside = max2(0.0, 1.0-fraction);
            g->q[k] = outside/(g->eps*g->eps);
            g->diag[k] = 2.0*g->sx+2.0*g->sy+g->q[k];
            g->b[k] = fraction + g->q[k]*v0(x,y);
            // Граничные значения внешнего прямоугольника переносятся в B.
            if (i == 1)   g->b[k] += g->sx*v0(g->x0,y);
            if (i == M-1) g->b[k] += g->sx*v0(g->x1,y);
            if (j == 1)   g->b[k] += g->sy*v0(x,g->y0);
            if (j == N-1) g->b[k] += g->sy*v0(x,g->y1);
        }
    }
    g->area_sum = area_sum;
}

static void free_problem(Problem *g) {
    free(g->q);
    free(g->diag);
    free(g->b);
}

static void apply_A(const Problem *g, const double *p, double *Ap) {
    #pragma omp parallel for schedule(static) default(none) shared(g, p, Ap) /*каждая итерация в свою ячейку*/
    for (int j = 1; j < g->N; ++j) {
        for (int i = 1; i < g->M; ++i) {
            const int k = (j-1)*g->nx + (i-1);
            double value = g->diag[k]*p[k];
            if (i > 1)       value -= g->sx*p[k-1];
            if (i < g->M-1)  value -= g->sx*p[k+1];
            if (j > 1)       value -= g->sy*p[k-g->nx];
            if (j < g->N-1) value -= g->sy*p[k+g->nx];
            Ap[k] = value;
        }
    }
}

static double inner(const Problem *g, const double *a, const double *b) {
    double sum = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:sum) default(none) shared(g, a, b)
    for (int k = 0; k < g->n; ++k) {
        sum += a[k]*b[k];
    }
    return g->hx*g->hy*sum;
}

static double energy(const Problem *g, const double *w, const double *r) {
    double sum = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:sum) default(none) shared(g, w, r)
    for (int k = 0; k < g->n; ++k) {
        sum += (g->b[k]+r[k])*w[k];
    }
    return -0.5*g->hx*g->hy*sum; /*Скалярное произведение расписали*/
}

static Stats solve_pcg(const Problem *g, double delta, double *w) {
    double *r  = checked_calloc((size_t)g->n, sizeof(double));
    double *z  = checked_calloc((size_t)g->n, sizeof(double));
    double *p  = checked_calloc((size_t)g->n, sizeof(double));
    double *Ap = checked_calloc((size_t)g->n, sizeof(double));
    Stats s = {0};
    double previous_energy = 0.0;    // J(0)=0
    const double t0 = omp_get_wtime(); // Настенные часы OpenMP: сравнимы между запусками
    const double bnorm = sqrt(inner(g, g->b, g->b));

    #pragma omp parallel for schedule(static) default(none) shared(g, r, z, p)
    for (int k = 0; k < g->n; ++k) {
        r[k] = g->b[k];          // r(0)=B, потому что w(0)=0
        z[k] = r[k]/g->diag[k];  // Dz=r => z=D^{-1}r
        p[k] = z[k];             // Первое направление p=z
    }
    double rho = inner(g, r, z);

    // Тут не распараллеливаем
    for (int iter = 0; iter < g->n; ++iter) {
        apply_A(g, p, Ap);              // q=A*p
        const double denominator = inner(g, p, Ap);
        if (!(denominator > 0.0) || !isfinite(denominator) ||
            !(rho > 0.0) || !isfinite(rho)) {
            fprintf(stderr, "PCG: численный сбой на итерации %d\n", iter+1);
            break;
        }
        double alpha = rho/denominator;
        const double step = fabs(alpha)*sqrt(inner(g, p, p));

        // Каждый поток изменяет свой w[k] и r[k]: конфликтов нет.
        #pragma omp parallel for schedule(static) default(none) shared(g, w, r, p, Ap, alpha)
        for (int k = 0; k < g->n; ++k) {
            w[k] += alpha*p[k];
            r[k] -= alpha*Ap[k];
        }
        const double J = energy(g, w, r);
        const double allowance = 1.e-12*max2(1.0, fabs(previous_energy));
        if (!isfinite(J) || J > previous_energy+allowance) {
            // Откат шага и перезапуск направления поиска, если J вырос.
            #pragma omp parallel for schedule(static) default(none) shared(g, w, r, z, p, Ap, alpha)
            for (int k = 0; k < g->n; ++k) {
                w[k] -= alpha*p[k];
                r[k] += alpha*Ap[k];
                z[k] = r[k]/g->diag[k];
                p[k] = z[k];
            }
            rho = inner(g, r, z);
            ++s.restarts;
            if (s.restarts > 10) {
                fprintf(stderr, "Слишком много перезапусков PCG\n");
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
        #pragma omp parallel for schedule(static) default(none) shared(g, z, r)
        for (int k = 0; k < g->n; ++k) {
            z[k] = r[k]/g->diag[k];
        }
        const double new_rho = inner(g, r, z);
        if (!(new_rho > 0.0) || !isfinite(new_rho)) {
            fprintf(stderr, "PCG: сбой предобусловленной невязки\n");
            break;
        }
        double beta = new_rho/rho;
        #pragma omp parallel for schedule(static) default(none) shared(g, p, z, beta)
        for (int k = 0; k < g->n; ++k) {
            p[k] = z[k]+beta*p[k];
        }
        rho = new_rho;
    }

    // Пересчитываем истинную невязку B-Aw, не полагаясь на рекуррентную r.
    apply_A(g, w, Ap);
    #pragma omp parallel for schedule(static) default(none) shared(g, r, Ap)
    for (int k = 0; k < g->n; ++k) {
        r[k] = g->b[k]-Ap[k];
    }
    s.residual_norm = sqrt(inner(g, r, r));
    s.relative_residual = bnorm > 0.0 ? s.residual_norm/bnorm : s.residual_norm;
    s.energy = energy(g, w, r);
    s.seconds = omp_get_wtime()-t0;
    free(r); free(z); free(p); free(Ap);
    return s;
}

/* Разбираем положительное целое число из аргументов командной строки. */
static int parse_positive_int(const char *text, const char *name) {
    char *end = NULL;
    const long value = strtol(text, &end, 10);
    if (*text == '\0' || *end != '\0' || value < 1 || value > INT_MAX) {
        fprintf(stderr, "Недопустимое значение %s: %s\n", name, text);
        exit(EXIT_FAILURE);
    }
    return (int)value;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "Usage: %s THREADS M N\n", argv[0]);
        return EXIT_FAILURE;
    }

    const int threads = parse_positive_int(argv[1], "THREADS");
    const int M = parse_positive_int(argv[2], "M");
    const int N = parse_positive_int(argv[3], "N");
    if (M < 2 || N < 2 || (double)(M-1)*(double)(N-1) > INT_MAX) {
        fprintf(stderr, "Invalid grid size\n");
        return EXIT_FAILURE;
    }

    omp_set_dynamic(0);           // Не уменьшать число потоков автоматически.
    omp_set_num_threads(threads);  // Запросить threads потоков OpenMP.

    int actual_threads = 0;
    #pragma omp parallel default(none) shared(actual_threads)
    {
        #pragma omp single
        actual_threads = omp_get_num_threads();
    }

    const double delta = 1.e-10;
    Problem g = {0};
    init_problem(&g, M, N);
    double *w = checked_calloc((size_t)g.n, sizeof(double));
    const Stats s = solve_pcg(&g, delta, w);

    printf("RESULT threads=%d actual_threads=%d M=%d N=%d "
           "iterations=%d time=%.9f converged=%d "
           "relative_residual=%.6e change_E=%.6e "
           "area=%.12g restarts=%d\n",
           threads, actual_threads, M, N,
           s.iterations, s.seconds, s.converged,
           s.relative_residual, s.change_norm,
           g.area_sum, s.restarts);
    
    free(w);
    free_problem(&g);

    return s.converged ? EXIT_SUCCESS : EXIT_FAILURE;
}
