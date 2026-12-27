/* Wake-up delay of 1 kHz real-time threads, one per CPU core . ./rtlat SECONDS [PRIORITY]
   Timer wake-ups only: a delay of the robot's network packets does not show here. Returns 1 when one is over LIMIT. */
#define LIMIT 300 /* us */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#define N 2000 /* histogram, 1 us each */
static int secs = 60, prio = 90;
static volatile sig_atomic_t stop;
static void end(int s) { (void)s; stop = 1; }
#define EV 150 /* us: from here on listed with the time of day */
#define NE 50 /* per core */
typedef struct { pthread_t t; int cpu, err, ne; long max, n, lost, h[N + 1], us[NE]; time_t at[NE]; } T;
static void *run(void *p) {
    T *a = p;
    struct sched_param s = {.sched_priority = prio};
    cpu_set_t c;
    CPU_ZERO(&c); CPU_SET(a->cpu, &c);
    a->err = pthread_setaffinity_np(pthread_self(), sizeof c, &c);
    if (!a->err) a->err = pthread_setschedparam(pthread_self(), SCHED_FIFO, &s);
    if (a->err) return NULL;
    struct timespec w, now;
    clock_gettime(CLOCK_MONOTONIC, &w);
    for (long i = 0; i < secs * 1000L && !stop; i++) {
        w.tv_nsec += 1000000;
        if (w.tv_nsec >= 1000000000) w.tv_nsec -= 1000000000, w.tv_sec++;
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &w, NULL)) ;
        clock_gettime(CLOCK_MONOTONIC, &now);
        long us = ((now.tv_sec - w.tv_sec) * 1000000000L + now.tv_nsec - w.tv_nsec) / 1000;
        if (us > a->max) a->max = us;
        a->h[us > N ? N : us]++, a->n++;
        if (us >= EV && a->ne < NE) a->at[a->ne] = time(NULL), a->us[a->ne++] = us;
        if (us >= 1000) a->lost += us / 1000, w = now; /* one stall is one sample, and this many lost cycles */
    }
    return NULL;
}
int main(int c, char **v) {
    if (c > 1) secs = atoi(v[1]);
    if (c > 2) prio = atoi(v[2]);
    if (secs < 1) return 2;
    signal(SIGTERM, end), signal(SIGINT, end); /* stopped early: still prints what it has */
    int n = sysconf(_SC_NPROCESSORS_ONLN);
    T *a = calloc(n, sizeof *a);
    long h[N + 1] = {0}, tot = 0, max = 0, lost = 0;
    if (!a || mlockall(MCL_CURRENT | MCL_FUTURE)) return perror("memory"), 2;
    for (int i = 0; i < n; i++) if (a[i].cpu = i, pthread_create(&a[i].t, NULL, run, &a[i])) return perror("thread"), 2;
    for (int i = 0; i < n; i++) {
        pthread_join(a[i].t, NULL);
        if (a[i].err) return fprintf(stderr, "no real-time priority (error %d)\n", a[i].err), 2;
        for (int k = 0; k <= N; k++) h[k] += a[i].h[k];
        tot += a[i].n, lost += a[i].lost;
        if (a[i].max > max) max = a[i].max;
    }
    long s = 0, p = 0, o1 = 0, o3 = 0;
    for (int k = 0; k <= N; k++) {
        s += h[k];
        if (!p && s * 1e4 >= tot * 9999.0) p = k + 1;
        if (k >= 100) o1 += h[k];
        if (k >= 300) o3 += h[k];
    }
    printf("%s priority %d, %d cores, %ld s: longest %ld us, 99.99%% %s %ld us, %ld over 100 us, %ld over 300 us (of %ld), %ld cycles lost\n  longest per core:",
           max > LIMIT ? "FAIL" : "PASS", prio, n, tot / n / 1000, max, p > N ? "not under" : "under", p > N ? N : p, o1, o3, tot, lost);
    for (int i = 0; i < n; i++) printf(" %ld", a[i].max);
    puts("");
    for (int i = 0; i < n; i++) for (int k = 0; k < a[i].ne; k++) {
        char b[16];
        strftime(b, sizeof b, "%T", localtime(&a[i].at[k]));
        printf("  late %s core %d: %ld us\n", b, i, a[i].us[k]);
    }
    return max > LIMIT;
}
