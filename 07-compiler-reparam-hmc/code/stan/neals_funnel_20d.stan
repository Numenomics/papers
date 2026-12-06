parameters {
  real v;
  vector[19] x;
}
model {
  v ~ normal(0, 3);
  x ~ normal(0, exp(v / 2));
}
