#include <windows.h>
#include <cstdio>
#include <io.h>
#include <fcntl.h>
void clop_binary(){_setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);}
void clop_write(double x){fwrite(&x,8,1,stdout);}
#include <cstdlib>
#include <cstring>
#include <cmath>
// CLOP_MATH=web: Ruffle web (wasm Rust `libm`, musl/FreeBSD msun) instead of Ruffle desktop
// (Windows UCRT). Same operations as games/clop/web_math.cjs; built with -ffp-contract=off.
namespace clop_web {
static inline uint32_t hi(double x){uint64_t b;memcpy(&b,&x,8);return (uint32_t)(b>>32);}
static inline uint32_t lo(double x){uint64_t b;memcpy(&b,&x,8);return (uint32_t)b;}
static inline double words(uint32_t h,uint32_t l){uint64_t b=((uint64_t)h<<32)|l;double x;memcpy(&x,&b,8);return x;}
static const double S1=-1.66666666666666324348e-01,S2=8.33333333332248946124e-03,S3=-1.98412698298579493134e-04,
 S4=2.75573137070700676789e-06,S5=-2.50507602534068634195e-08,S6=1.58969099521155010221e-10;
static const double C1=4.16666666666666019037e-02,C2=-1.38888888888741095749e-03,C3=2.48015872894767294178e-05,
 C4=-2.75573143513906633035e-07,C5=2.08757232129817482790e-09,C6=-1.13596475577881948265e-11;
static double k_sin(double x,double y,int iy){double z=x*x,w=z*z,r=S2+z*(S3+z*S4)+z*w*(S5+z*S6),v=z*x;
 return iy==0?x+v*(S1+z*r):x-((z*(0.5*y-v*r)-y)-v*S1);}
static double k_cos(double x,double y){double z=x*x,w=z*z,r=z*(C1+z*(C2+z*C3))+w*w*(C4+z*(C5+z*C6)),hz=0.5*z,ww=1.0-hz;
 return ww+(((1.0-ww)-hz)+(z*r-x*y));}
static const double TOINT=1.5/2.2204460492503131e-16,INV_PIO2=6.36619772367581382433e-01,
 PIO2_1=1.57079632673412561417e+00,PIO2_1T=6.07710050650619224932e-11,PIO2_2=6.07710050630396597660e-11,
 PIO2_2T=2.02226624879595063154e-21,PIO2_3=2.02226624871116645580e-21,PIO2_3T=8.47842766036889956997e-32;
static int medium(double x,uint32_t ix,double *y){
 double fn=(x*INV_PIO2+TOINT)-TOINT;int n=(int)fn,ex=(int)(ix>>20);
 double r=x-fn*PIO2_1,w=fn*PIO2_1T,y0=r-w;int ey=(int)((hi(y0)>>20)&0x7ff);
 if(ex-ey>16){double t=r;w=fn*PIO2_2;r=t-w;w=fn*PIO2_2T-((t-r)-w);y0=r-w;ey=(int)((hi(y0)>>20)&0x7ff);
  if(ex-ey>49){t=r;w=fn*PIO2_3;r=t-w;w=fn*PIO2_3T-((t-r)-w);y0=r-w;}}
 y[0]=y0;y[1]=(r-y0)-w;return n;}
static int multiple(double x,int k,double *y){
 if(hi(x)>>31){double z=x+k*PIO2_1,y0=z+k*PIO2_1T;y[0]=y0;y[1]=(z-y0)+k*PIO2_1T;return -k;}
 double z=x-k*PIO2_1,y0=z-k*PIO2_1T;y[0]=y0;y[1]=(z-y0)-k*PIO2_1T;return k;}
static int rem_pio2(double x,double *y){
 uint32_t ix=hi(x)&0x7fffffff;
 if(ix<=0x400f6a7a){if((ix&0xfffff)==0x921fb)return medium(x,ix,y);return multiple(x,ix<=0x4002d97c?1:2,y);}
 if(ix<=0x401c463b){
  if(ix<=0x4015fdbc)return ix==0x4012d97c?medium(x,ix,y):multiple(x,3,y);
  return ix==0x401921fb?medium(x,ix,y):multiple(x,4,y);}
 if(ix<0x413921fb)return medium(x,ix,y);
 fprintf(stderr,"CLOP web math: large rem_pio2 is not ported\n");abort();}
static double sin(double x){uint32_t ix=hi(x)&0x7fffffff;double y[2];
 if(ix<=0x3fe921fb)return ix<0x3e500000?x:k_sin(x,0,0);
 if(ix>=0x7ff00000)return x-x;
 switch(rem_pio2(x,y)&3){case 0:return k_sin(y[0],y[1],1);case 1:return k_cos(y[0],y[1]);case 2:return -k_sin(y[0],y[1],1);default:return -k_cos(y[0],y[1]);}}
static double cos(double x){uint32_t ix=hi(x)&0x7fffffff;double y[2];
 if(ix<=0x3fe921fb)return ix<0x3e46a09e?1.0:k_cos(x,0);
 if(ix>=0x7ff00000)return x-x;
 switch(rem_pio2(x,y)&3){case 0:return k_cos(y[0],y[1]);case 1:return -k_sin(y[0],y[1],1);case 2:return -k_cos(y[0],y[1]);default:return k_sin(y[0],y[1],1);}}
static const double PIO2_HI=1.57079632679489655800e+00,PIO2_LO=6.12323399573676603587e-17,X1P_120=7.52316384526264005099991383822e-37,
 PS0=1.66666666666666657415e-01,PS1=-3.25565818622400915405e-01,PS2=2.01212532134862925881e-01,
 PS3=-4.00555345006794114027e-02,PS4=7.91534994289814532176e-04,PS5=3.47933107596021167570e-05,
 QS1=-2.40339491173441421878e+00,QS2=2.02094576023350569471e+00,QS3=-6.88283971605453293030e-01,QS4=7.70381505559019352791e-02;
static double R(double z){double p=z*(PS0+z*(PS1+z*(PS2+z*(PS3+z*(PS4+z*PS5)))));double q=1.0+z*(QS1+z*(QS2+z*(QS3+z*QS4)));return p/q;}
static double acos(double x){uint32_t hx=hi(x),ix=hx&0x7fffffff;
 if(ix>=0x3ff00000){if(((ix-0x3ff00000)|lo(x))==0)return (hx>>31)?2*PIO2_HI+X1P_120:0;return NAN;}
 if(ix<0x3fe00000)return ix<=0x3c600000?PIO2_HI+X1P_120:PIO2_HI-(x-(PIO2_LO-x*R(x*x)));
 if(hx>>31){double z=(1.0+x)*0.5,s=std::sqrt(z),w=R(z)*s-PIO2_LO;return 2*(PIO2_HI-(s+w));}
 double z=(1.0-x)*0.5,s=std::sqrt(z),df=words(hi(s),0),c=(z-df*df)/(s+df),w=R(z)*s+c;return 2*(df+w);}
static double unported(double){fprintf(stderr,"CLOP web math: unported transcendental called\n");abort();}
}
static int clop_math_mode(){
 const char *mode=getenv("CLOP_MATH");
 if(!mode||!strcmp(mode,"desktop"))return 0;
 if(!strcmp(mode,"web"))return 1;
 fprintf(stderr,"CLOP_MATH must be desktop or web\n");abort();}
static const bool clop_web_math=clop_math_mode()==1;
static HMODULE crt=LoadLibraryA("ucrtbase.dll");
double clop_sin(double x){if(clop_web_math)return clop_web::sin(x);static auto f=(double (*)(double))GetProcAddress(crt,"sin");return f(x);}
double clop_cos(double x){if(clop_web_math)return clop_web::cos(x);static auto f=(double (*)(double))GetProcAddress(crt,"cos");return f(x);}
double clop_tan(double x){if(clop_web_math)return clop_web::unported(x);static auto f=(double (*)(double))GetProcAddress(crt,"tan");return f(x);}
double clop_asin(double x){if(clop_web_math)return clop_web::unported(x);static auto f=(double (*)(double))GetProcAddress(crt,"asin");return f(x);}
double clop_acos(double x){if(clop_web_math)return clop_web::acos(x);static auto f=(double (*)(double))GetProcAddress(crt,"acos");return f(x);}
double clop_atan(double x){if(clop_web_math)return clop_web::unported(x);static auto f=(double (*)(double))GetProcAddress(crt,"atan");return f(x);}
double clop_atan2(double x,double y){if(clop_web_math)return clop_web::unported(x);static auto f=(double (*)(double,double))GetProcAddress(crt,"atan2");return f(x,y);}
double clop_exp(double x){if(clop_web_math)return clop_web::unported(x);static auto f=(double (*)(double))GetProcAddress(crt,"exp");return f(x);}
double clop_log(double x){if(clop_web_math)return clop_web::unported(x);static auto f=(double (*)(double))GetProcAddress(crt,"log");return f(x);}
