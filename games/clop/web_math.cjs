'use strict';
// Ruffle web's AVM2 Math: Rust std on wasm32 links the `libm` crate (musl/FreeBSD msun),
// not the Windows UCRT used by Ruffle desktop. CLOP's physics calls only sin, cos and acos;
// these are ported operation for operation (round-to-nearest f64, no contraction).
const f=new Float64Array(1),u=new Uint32Array(f.buffer);
const hi=x=>{f[0]=x;return u[1];},lo=x=>{f[0]=x;return u[0];};
const fromWords=(h,l)=>{u[1]=h>>>0;u[0]=l>>>0;return f[0];};
const S1=-1.66666666666666324348e-01,S2=8.33333333332248946124e-03,S3=-1.98412698298579493134e-04,
 S4=2.75573137070700676789e-06,S5=-2.50507602534068634195e-08,S6=1.58969099521155010221e-10;
const C1=4.16666666666666019037e-02,C2=-1.38888888888741095749e-03,C3=2.48015872894767294178e-05,
 C4=-2.75573143513906633035e-07,C5=2.08757232129817482790e-09,C6=-1.13596475577881948265e-11;
function kSin(x,y,iy){const z=x*x,w=z*z,r=S2+z*(S3+z*S4)+z*w*(S5+z*S6),v=z*x;
 return iy===0?x+v*(S1+z*r):x-((z*(0.5*y-v*r)-y)-v*S1);}
function kCos(x,y){const z=x*x,w=z*z,r=z*(C1+z*(C2+z*C3))+w*w*(C4+z*(C5+z*C6)),hz=0.5*z,ww=1.0-hz;
 return ww+(((1.0-ww)-hz)+(z*r-x*y));}
const TOINT=1.5/2.2204460492503131e-16,INV_PIO2=6.36619772367581382433e-01,
 PIO2_1=1.57079632673412561417e+00,PIO2_1T=6.07710050650619224932e-11,PIO2_2=6.07710050630396597660e-11,
 PIO2_2T=2.02226624879595063154e-21,PIO2_3=2.02226624871116645580e-21,PIO2_3T=8.47842766036889956997e-32;
function medium(x,ix){
 const fn=(x*INV_PIO2+TOINT)-TOINT,n=fn|0,ex=ix>>>20;
 let r=x-fn*PIO2_1,w=fn*PIO2_1T,y0=r-w,ey=(hi(y0)>>>20)&0x7ff;
 if(ex-ey>16){let t=r;w=fn*PIO2_2;r=t-w;w=fn*PIO2_2T-((t-r)-w);y0=r-w;ey=(hi(y0)>>>20)&0x7ff;
  if(ex-ey>49){t=r;w=fn*PIO2_3;r=t-w;w=fn*PIO2_3T-((t-r)-w);y0=r-w;}}
 return [n,y0,(r-y0)-w];
}
function multiple(x,k){
 if(hi(x)>>>31){const z=x+k*PIO2_1,y0=z+k*PIO2_1T;return [-k,y0,(z-y0)+k*PIO2_1T];}
 const z=x-k*PIO2_1,y0=z-k*PIO2_1T;return [k,y0,(z-y0)-k*PIO2_1T];
}
function remPio2(x){
 const ix=hi(x)&0x7fffffff;
 if(ix<=0x400f6a7a){if((ix&0xfffff)===0x921fb)return medium(x,ix);return multiple(x,ix<=0x4002d97c?1:2);}
 if(ix<=0x401c463b){
  if(ix<=0x4015fdbc)return ix===0x4012d97c?medium(x,ix):multiple(x,3);
  return ix===0x401921fb?medium(x,ix):multiple(x,4);
 }
 if(ix<0x413921fb)return medium(x,ix);
 throw Error('CLOP web math: |x| >= 2^20*pi/2 reduction is not ported: '+x);
}
function sin(x){const ix=hi(x)&0x7fffffff;
 if(ix<=0x3fe921fb)return ix<0x3e500000?x:kSin(x,0,0);
 if(ix>=0x7ff00000)return x-x;
 const [n,y0,y1]=remPio2(x);
 switch(n&3){case 0:return kSin(y0,y1,1);case 1:return kCos(y0,y1);case 2:return -kSin(y0,y1,1);default:return -kCos(y0,y1);}}
function cos(x){const ix=hi(x)&0x7fffffff;
 if(ix<=0x3fe921fb)return ix<0x3e46a09e?1.0:kCos(x,0);
 if(ix>=0x7ff00000)return x-x;
 const [n,y0,y1]=remPio2(x);
 switch(n&3){case 0:return kCos(y0,y1);case 1:return -kSin(y0,y1,1);case 2:return -kCos(y0,y1);default:return kSin(y0,y1,1);}}
const PIO2_HI=1.57079632679489655800e+00,PIO2_LO=6.12323399573676603587e-17,X1P_120=7.52316384526264005099991383822e-37,
 PS0=1.66666666666666657415e-01,PS1=-3.25565818622400915405e-01,PS2=2.01212532134862925881e-01,
 PS3=-4.00555345006794114027e-02,PS4=7.91534994289814532176e-04,PS5=3.47933107596021167570e-05,
 QS1=-2.40339491173441421878e+00,QS2=2.02094576023350569471e+00,QS3=-6.88283971605453293030e-01,QS4=7.70381505559019352791e-02;
const R=z=>z*(PS0+z*(PS1+z*(PS2+z*(PS3+z*(PS4+z*PS5)))))/(1.0+z*(QS1+z*(QS2+z*(QS3+z*QS4))));
function acos(x){const hx=hi(x),ix=hx&0x7fffffff;
 if(ix>=0x3ff00000){if(((ix-0x3ff00000)|lo(x))===0)return hx>>>31?2*PIO2_HI+X1P_120:0;return 0/(x-x);}
 if(ix<0x3fe00000)return ix<=0x3c600000?PIO2_HI+X1P_120:PIO2_HI-(x-(PIO2_LO-x*R(x*x)));
 if(hx>>>31){const z=(1.0+x)*0.5,s=Math.sqrt(z),w=R(z)*s-PIO2_LO;return 2*(PIO2_HI-(s+w));}
 const z=(1.0-x)*0.5,s=Math.sqrt(z),df=fromWords(hi(s),0),c=(z-df*df)/(s+df),w=R(z)*s+c;return 2*(df+w);}
module.exports={sin,cos,acos};
