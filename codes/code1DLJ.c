#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include <fftw3.h>
#include<limits.h>


#define MIN(x,y) ((x<y)? x : y)
#define MAX(x,y) ((x>y)? x : y)

#define PI 3.14159265358979
#define R 0.5
#define sigma 1
#define dx 0.001
#define mu -3.8214630890212753//.6045291013//-3.8214630890212753
#define rhob 0.6141049274747653//.304665//0.6141049274747653//0.029887990915429933//

#define rc 2.5

#define N 99999
#define L (dx*N)

#define K (N/2+1)//Nx/2+1 
#define NiR (R/dx)
#define NiLJ ((int)(rc/dx))//rc/dz
#define R2 R*R



const double alpha=0.01;
const double rmin=pow(2.,1./6);
const double eps=1.0;
double ew=0.0;
double dev;

double rho[N],rhonew[N],rhocopy[N],Vext[N],rhotemp[N],Ufilter[N];

double n0[N],n1[N],n2[N],n3[N],n1v[N],n2v[N];
double dphidn0[N],dphidn1[N],dphidn2[N],dphidn3[N],dphidn1v[N],dphidn2v[N];
double c1[N];
double c1_temp[N];

void getomega2(),getomega3(),getomega1(),getomega0(),getomega1v(),getomega2v(),getn(),getc1_fmt(),getVext(),rhoinit(),rhocpy(),filterrho(),iterate(),getUfilterFFT(),getc1_LJ();
void add_c(double*, double*),add_cv(double*, double*);
void conv_FFT(double*, fftw_complex*,double*);
void write_rho(double,int,int);

fftw_complex  omega3[K];
fftw_complex  omega2[K];
fftw_complex  omega1[K];
fftw_complex  omega0[K];

fftw_complex omega1v[K];
fftw_complex omega2v[K];
fftw_complex UfilterFFT[K];

void getomega2()
{
	double dk=2.*PI/L;
	double k=0.;
	omega2[0][0]=4.*PI*R2;
	omega2[0][1]=0.;
	
	for(int i=1;i<K;i++)
	{
		k=dk*i;
		omega2[i][0]=4.*PI*R/k*sin(k*R);
		omega2[i][1]=0.;
	}
}

void getomega3()
{
	double dk=2.*PI/L;
	double k=0.;
	omega3[0][0]=4./3*PI*R2*R;
	omega3[0][1]=0.;
	
	for(int i=1;i<K;i++)
	{
		k=dk*i;
		omega3[i][0]=2.*PI*R2/k*sin(k*R) - (2.*PI/(k*k*k))*(2.*k*R*cos(k*R)+(-2.+k*k*R2)*sin(k*R));
		omega3[i][1]=0.;
	}
}

void getomega1()
{
	for(int i=0;i<K;i++)
	{
		omega1[i][0]=omega2[i][0]/(4.*PI*R);
		omega1[i][1]=0.0;
	}
}

void getomega0()
{
	for(int i=0;i<K;i++)
	{
		omega0[i][0]=omega2[i][0]/(4.*PI*R2);
		omega0[i][1]=0.0;
	}
}

void getomega2v()
{
	double dk=2.*PI/L;
	double k=0.;
	omega2v[0][0]=0.0;
	omega2v[0][1]=0.;
	
	for(int i=1;i<K;i++)
	{
		k=dk*i;
		omega2v[i][0]=0.0;
		omega2v[i][1]=(-4.*PI)*(-k*R*cos(k*R)+sin(k*R))/(k*k);
	}
}

void getomega1v()
{
	for(int i=0;i<K;i++)
	{
		omega1v[i][0]=0.0;
		omega1v[i][1]=omega2v[i][1]/(4.*PI*R);
	}
}


void getn()
{
	for(int i=0;i<N;i++)
	{
		n0[i]=0;
		n1[i]=0;
		n2[i]=0;
		n3[i]=0;
		n1v[i]=0;
		n2v[i]=0;
	}
	
	conv_FFT(rhocopy, omega0, n0);
	conv_FFT(rhocopy, omega1, n1);
	conv_FFT(rhocopy, omega2,n2);
	conv_FFT(rhocopy, omega3, n3);
	conv_FFT(rhocopy, omega1v, n1v);
	conv_FFT(rhocopy, omega2v, n2v);
}

void conv_FFT(double *f, fftw_complex *fft_g,double *h2)
{
	fftw_complex *fft_f=fftw_alloc_complex((size_t) K);
	fftw_complex *fft_h=fftw_alloc_complex((size_t) K);
	
	
	fftw_plan ff = fftw_plan_dft_r2c_1d(N, f, fft_f, FFTW_ESTIMATE);
  fftw_execute(ff);
	
  
  
  for (int i = 0; i < K; ++i) {
        double a = fft_f[i][0], b = fft_f[i][1];
        double c = fft_g[i][0], d = fft_g[i][1]; 
        fft_h[i][0] = a*c - b*d;
        fft_h[i][1] = a*d + b*c;
    }
  
  
	fftw_plan fh= fftw_plan_dft_c2r_1d(N,fft_h,h2,FFTW_ESTIMATE);
	fftw_execute(fh);
	
	
	fftw_destroy_plan(ff);
	fftw_destroy_plan(fh);
	
	
	for(int i=0;i<N;i++)
	h2[i]=(h2[i]/N);
	
	fftw_free(fft_f);
  fftw_free(fft_h);
}

void add_c(double *c1, double *c1_temp)
{
	for(int i=0;i<N;i++)
	c1[i]-=c1_temp[i];
}

void add_cv(double *c1, double *c1_temp)
{
	for(int i=0;i<N;i++)
	c1[i]+=c1_temp[i];
}


void getc1_fmt()
{
	
		for(int i=0;i<N;i++)
			{
				dphidn0[i] = -log(1-n3[i]);
				dphidn1[i] =  n2[i]/(1-n3[i]);
				dphidn2[i] = n1[i]/(1-n3[i]) + (3*n2[i]*n2[i] - 3*(n2v[i]*n2v[i]))/(24*PI*(1-n3[i])*(1-n3[i]));
				dphidn3[i] = n0[i]/(1-n3[i]) + (n1[i]*n2[i] - n1v[i]*n2v[i])/(1-n3[i])/(1-n3[i]) + (n2[i]*n2[i]*n2[i] - 3*n2[i]*(n2v[i]*n2v[i]))/12/PI/(1-n3[i])/(1-n3[i])/(1-n3[i]);
				dphidn1v[i] = -n2v[i]/(1-n3[i]);
				dphidn2v[i] = -n1v[i]/(1-n3[i]) - 3*n2[i]*n2v[i]/(12*PI*(1-n3[i])*(1-n3[i]));
			}
	

		for(int i=0;i<N;i++)
			{
				c1[i]=0.;
			}
	
	conv_FFT(dphidn0, omega0, c1_temp);
	add_c(c1,c1_temp);
	conv_FFT(dphidn1, omega1, c1_temp);
	add_c(c1,c1_temp);
	conv_FFT(dphidn2, omega2, c1_temp);
	add_c(c1,c1_temp);
	conv_FFT(dphidn3, omega3, c1_temp);
	add_c(c1,c1_temp);
	conv_FFT(dphidn1v, omega1v, c1_temp);
	add_cv(c1,c1_temp);
	conv_FFT(dphidn2v, omega2v, c1_temp);
	add_cv(c1,c1_temp);
	
}

void getVext(){
	for(int i=0;i<NiR;i++)
		Vext[i]=1000.;

	for(int i=NiR;i<N;i++)
		Vext[i] = eps*ew*(2./15*pow(dx*i,-9)-pow(dx*i,-3));
}

void rhoinit(){
	for(int i=NiR;i<N;i++)
	rho[i]=rhob*exp(-Vext[i]);
	for(int i=0;i<NiR;i++)
	rho[i]=0.0;
}

void rhocpy()
{
	for(int i=0;i<N;i++)
		rhocopy[i]=rho[i];
	
	for(int i=N-NiR+1;i<N;i++)
		rhocopy[i]=0.0;
}


void filterrho()
{
	for(int i=N-3*NiLJ;i<N;i++)
		rho[i]=rhob;
}

void iterate(){	
	rhocpy();
	getn();
	getc1_fmt();
	getc1_LJ();
	dev=0.0;
	double muex=mu-log(rhob);
	int iend=N-3*NiLJ;
	//printf("%f %f\n",muex,-c1[N/2]);
	for(int i=0;i<iend;i++)
		rhonew[i]=rhob*exp(-Vext[i]+c1[i]+muex);
	
	
	for(int i=0;i<iend;i++)
	dev+=fabs(rhonew[i]-rho[i]);
	dev*=dx;
	
	
	for(int i=0;i<iend;i++)
		rho[i]=alpha*rhonew[i] + (1-alpha)*rho[i];
	
	
	//filterrho();

}

void write_rho(double elapsed,int count_iter,int batch_count)
{
	char fname[100];
	sprintf(fname,"../data/rho1Deps%few%fdx%frhob%fL%f.dat",eps,ew,dx,rhob,L);
	FILE *F=fopen(fname,"w");
	for(int i=0;i<N;i++)
	{
		fprintf(F,"%d %f %f %f\n",i,dx*i,rho[i],rho[i]/rhob);
	}
	fprintf(F,"------------------\n%d x %d cycles time: %f s\ndev :%f",batch_count,count_iter,elapsed,dev);
	fclose(F);
}

double getU(double z)
{
	if(z>=rc)
	return 0.;
	if(z>=rmin)
	return (.4*pow(z,-10)-pow(z,-4)-.4*pow(rc,-10)+pow(rc,-4));
	return .5*(z*z-rmin*rmin)+.4*pow(rmin,-10)-pow(rmin,-4)-.4*pow(rc,-10)+pow(rc,-4);
}

void getUfilterFFT()
{
	for(int i=1;i<=NiLJ;i++)
	{
		double z=dx*i;
		Ufilter[i]=eps*getU(z)*2*PI;
		Ufilter[N-i]=eps*getU(z)*2*PI;
	}
	Ufilter[0]=eps*getU(0.)*2*PI;
	
	
	
	fftw_plan fU = fftw_plan_dft_r2c_1d(N, Ufilter, UfilterFFT, FFTW_ESTIMATE);
	fftw_execute(fU);
	
	
	for(int i=0;i<K;i++)
	{
		UfilterFFT[i][0]*=dx;
		UfilterFFT[i][1]*=dx;
	}
	
  fftw_destroy_plan(fU);
}

void getc1_LJ()
{
	for(int i=N-NiLJ+1;i<N;i++)
		rhocopy[i]=0.0;
	
	conv_FFT(rhocopy,UfilterFFT, c1_temp);
	add_c(c1,c1_temp);
}

void main(int argc,char *argv[])
{
	
	ew=atof(argv[1]);
	int batch_count=atoi(argv[2]);
	
	clock_t start = clock();clock_t end;
	double elapsed;
	
	getVext();
	rhoinit();
	getUfilterFFT();
	getomega3();
	getomega2();
	getomega1();
	getomega0();
	getomega2v();
	getomega1v();
	
	
	for(int i=1;i<=INT_MAX;++i)
	{	
		for(int j=1;j<=batch_count;j++)
			iterate();
		end = clock();
		elapsed = (double)(end - start) / CLOCKS_PER_SEC;
		write_rho(elapsed,i,batch_count);
		printf("%dx%d batches completed; dev: %f; time: %f s\n",i,batch_count,dev,elapsed);
	}
}


