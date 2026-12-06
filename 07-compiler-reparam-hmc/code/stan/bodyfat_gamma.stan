data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector<lower=0>[N] y;
}
parameters {
  real b0;
  vector[K] beta;
  real<lower=0> alpha;
}
model {
  b0 ~ normal(3.0, 1.0);
  beta ~ normal(0.0, 1.0);
  alpha ~ gamma(2.0, 0.1);
  vector[N] rate = alpha * exp(-(b0 + X * beta));
  y ~ gamma(alpha, rate);
}
