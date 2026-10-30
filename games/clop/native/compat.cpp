#include <windows.h>
#include <cstdio>
#include <io.h>
#include <fcntl.h>
void clop_binary(){_setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);}
void clop_write(double x){fwrite(&x,8,1,stdout);}
static HMODULE crt=LoadLibraryA("ucrtbase.dll");
double clop_sin(double x){static auto f=(double (*)(double))GetProcAddress(crt,"sin");return f(x);}
double clop_cos(double x){static auto f=(double (*)(double))GetProcAddress(crt,"cos");return f(x);}
double clop_tan(double x){static auto f=(double (*)(double))GetProcAddress(crt,"tan");return f(x);}
double clop_asin(double x){static auto f=(double (*)(double))GetProcAddress(crt,"asin");return f(x);}
double clop_acos(double x){static auto f=(double (*)(double))GetProcAddress(crt,"acos");return f(x);}
double clop_atan(double x){static auto f=(double (*)(double))GetProcAddress(crt,"atan");return f(x);}
double clop_atan2(double x,double y){static auto f=(double (*)(double,double))GetProcAddress(crt,"atan2");return f(x,y);}
double clop_exp(double x){static auto f=(double (*)(double))GetProcAddress(crt,"exp");return f(x);}
double clop_log(double x){static auto f=(double (*)(double))GetProcAddress(crt,"log");return f(x);}
