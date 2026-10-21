// Ruffle 0.6 matrix arithmetic: f32 coefficients and integer twips, nearest-even.
// Mirrors the pinned runtime semantics, without any renderer or display tree.
'use strict';
const Math=require('./native_math.cjs');
const f=Math.fround;
function round(x){if(!Number.isFinite(x))return 0;if(x>=2147483648)return -2147483648;const n=Math.floor(x),r=x-n;return Math.max(-2147483648,r>.5?n+1:r<.5?n:(n%2?n+1:n));}
const sum=(a,b)=>f(f(a)+f(b));
function matrix(a){return [f(a[0]),f(a[1]),f(a[2]),f(a[3]),Math.trunc(a[4]*20),Math.trunc(a[5]*20)];}
function mul(a,b){return [sum(f(a[0]*b[0]),f(a[2]*b[1])),sum(f(a[1]*b[0]),f(a[3]*b[1])),sum(f(a[0]*b[2]),f(a[2]*b[3])),sum(f(a[1]*b[2]),f(a[3]*b[3])),(round(sum(f(a[0]*f(b[4])),f(a[2]*f(b[5]))))+a[4])|0,(round(sum(f(a[1]*f(b[4])),f(a[3]*f(b[5]))))+a[5])|0];}
function inverse(m){const det=f(f(m[0]*m[3])-f(m[1]*m[2])),tx=f(m[4]),ty=f(m[5]);return [f(m[3]/det),f(m[1]/-det),f(m[2]/-det),f(m[0]/det),round(f(f(f(m[3]*tx)-f(m[2]*ty))/-det)),round(f(f(f(m[1]*tx)-f(m[0]*ty))/det))];}
function point(m,p){return [(round(sum(f(m[0]*f(p[0])),f(m[2]*f(p[1]))))+m[4])|0,(round(sum(f(m[1]*f(p[0])),f(m[3]*f(p[1]))))+m[5])|0];}
function bodyMatrix(d,skew){const a=d[2]*Math.PI/180;return [f(d[3]*Math.cos(a)),f(d[3]*Math.sin(a)),f(-d[4]*Math.sin(a+skew)),f(d[4]*Math.cos(a+skew)),Math.trunc(d[0]*20),Math.trunc(d[1]*20)];}
module.exports={matrix,mul,inverse,point,bodyMatrix};
