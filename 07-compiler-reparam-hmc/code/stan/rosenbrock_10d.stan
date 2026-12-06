parameters {
  vector[10] theta;
}
model {
  for (k in 1:5) {
    real x_e = theta[2 * k - 1];
    real x_o = theta[2 * k];
    target += -50.0 * square(x_o - square(x_e)) - 0.5 * square(1.0 - x_e);
  }
}
