/* LTC adapter for https://github.com/bjohnsonfl/Madgwick_Filter (MIT).
   Keep the upstream equations and supply the two configuration macros. */
static float gain;
#define BETA gain
#define DELTA_T 0.005f
#include "../third_party/Madgwick_Filter/madgwickFilter.c"

__declspec(dllexport) int ltc_update(float *q, float beta, float ax, float ay, float az,
                                     float wx, float wy, float wz) {
    gain = beta;
    q_est.q1=q[0]; q_est.q2=q[1]; q_est.q3=q[2]; q_est.q4=q[3];
    imu_filter(ax,ay,az,wx,wy,wz);
    if (!isfinite(quat_Norm(q_est))) return 0;
    q[0]=q_est.q1; q[1]=q_est.q2; q[2]=q_est.q3; q[3]=q_est.q4;
    return 1;
}
