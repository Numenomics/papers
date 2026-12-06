data {
  int<lower=1> N;
  int<lower=1> J_proj;
  int<lower=1> J_lang;
  vector<lower=0, upper=1>[N] y;
  vector[N] alg;
  vector[N] loc_z;
  vector[N] fix_z;
  array[N] int<lower=1, upper=J_proj> proj_idx;
  array[N] int<lower=1, upper=J_lang> lang_idx;
}
parameters {
  real b0;
  real b_alg;
  real b_loc;
  real b_fix;
  vector[J_proj] u_proj;
  vector[J_lang] u_lang;
  real<lower=0> sp;
  real<lower=0> sl;
  real<lower=0> phi;
}
model {
  b0 ~ normal(-2.0, 1.0);
  b_alg ~ normal(0.0, 0.25);
  b_loc ~ normal(0.0, 0.25);
  b_fix ~ normal(0.0, 0.25);
  sp ~ weibull(2.0, 1.0);
  sl ~ weibull(2.0, 1.0);
  phi ~ gamma(6.25, 0.125);
  u_proj ~ normal(0.0, sp);
  u_lang ~ normal(0.0, sl);

  vector[N] eta = b0 + b_alg * alg + b_loc * loc_z + b_fix * fix_z
                  + u_proj[proj_idx] + u_lang[lang_idx];
  vector[N] mu = fmin(fmax(inv_logit(eta), 1e-7), 1.0 - 1e-7);
  y ~ beta(mu * phi, (1.0 - mu) * phi);
}
