#include <string>
#include <gmpxx.h>
#include <iostream>
#include <vector>
int recover() {
  int start,end;
  std::cin >> start >> end;
  std::vector<mpz_class> sum(end-start+1);
  int c,e,n;
  while (std::cin >> c >> e >> n) {
    std::vector<mpz_class> a(std::max(1,end-e+1));
    a[0]=c;
    for(int j=0;j<n;j++){
      int k,m;std::cin>>k>>m;
      for(int s=0;s<std::abs(m);s++){
        if(m>0) { for(int i=(int)a.size()-1;i>=k;i--) a[i]-=a[i-k]; }
        else { for(int i=k;i<(int)a.size();i++) a[i]+=a[i-k]; }
      }
    }
    for(int i=0;i<=end-e;i++) sum[e+i-start]+=a[i];
  }
  for(int i=0;i<(int)sum.size();i++) if(sum[i]!=0) std::cout<<i+start<<" "<<sum[i]<<"\n";
  return 0;
}

// Evaluate a cleared Laurent numerator and its proposed polynomial quotient.
// Input exponents already use disjoint monomial slots and a certified digit bound.
#include <gmpxx.h>
#include <iostream>
#include <vector>
void times_binomial(mpz_class& value, unsigned long shift, mpz_class& tmp) {
    mpz_mul_2exp(tmp.get_mpz_t(), value.get_mpz_t(), shift);
    value -= tmp;
}
int certify() {
    unsigned int rows;
    if (!(std::cin >> rows)) return 2;
    mpz_class sum=0,term,tmp;
    for (unsigned int i=0;i<rows;i++) {
        long c; unsigned long shift,n,k;
        if (!(std::cin>>c>>shift>>n)) return 2;
        term=c;
        for(unsigned long j=0;j<n;j++) {
            if (!(std::cin>>k)) return 2;
            times_binomial(term,k,tmp);
        }
        mpz_mul_2exp(term.get_mpz_t(),term.get_mpz_t(),shift);
        sum+=term;
    }
    unsigned long n,b;
    if (!(std::cin>>n>>b)) return 2;
    std::vector<unsigned long> factors(b);
    for (auto &e:factors) if(!(std::cin>>e)) return 2;
    // Encode terms from low degree as sparse signed limbs; use nonnegative
    // positive and negative accumulators so bit insertion is linear in digits.
    mpz_class positive=0,negative=0; unsigned long last=0;
    for(unsigned long j=0;j<n;j++) {
        long c; unsigned long shift;
        if(!(std::cin>>c>>shift)) return 2;
        if(j && shift>=last) return 2;
        last=shift;
        auto& a=c>0 ? positive : negative;
        auto magnitude=static_cast<unsigned long>(std::abs(c));
        for(unsigned long bit=0;magnitude;magnitude>>=1,bit++)
            if(magnitude&1) mpz_setbit(a.get_mpz_t(),shift+bit);
    }
    term=positive-negative;
    for(auto e:factors) times_binomial(term,e,tmp);
    if(sum!=term) return 1;
    std::cout<<"cleared polynomial identity verified"<<std::endl;
    return 0;
}

int main(int argc,char** argv) {
    if(argc!=2) return 2;
    const std::string mode=argv[1];
    if(mode=="recover") return recover();
    if(mode=="certify") return certify();
    return 2;
}
