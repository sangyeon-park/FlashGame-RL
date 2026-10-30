#include <cstring>
#include <cstdint>
inline double clopInvSqrt(double x){float f=(float)x;int32_t i;memcpy(&i,&f,4);i=0x5f3759df-(i>>1);memcpy(&f,&i,4);double y=f;return y*(1.5-.5*x*y*y);}
void clop_binary();void clop_write(double);
int clop_in_packet();int clop_in_u32(int offset);int clop_in_u8(int offset);
void clop_out_begin();void clop_out_u32(int x);void clop_out_u8(int x);void clop_out_f32(double x);void clop_out_send();void clop_out_error(const char *message);
double clop_sin(double x);
double clop_cos(double x);
double clop_tan(double x);
double clop_asin(double x);
double clop_acos(double x);
double clop_atan(double x);
double clop_atan2(double x,double y);
double clop_exp(double x);
double clop_log(double x);
