# Part 1: Setting Up

library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

# Part 2: Penalized Regression: Forecasting Unemploymenyt with 121 Predictors 

fm = read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u = fm |>  mutate(y_next = lead(UNRATE)) |>
  filter(!is.na(y_next))

X = fm_u |> select(-date, -y_next) |> as.matrix()
y = fm_u$y_next

train = fm_u$date < as.Date("1979-12-01")
val = fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01")

X_train = X[train,]
y_train = y[train]
X_val = X[val,]
y_val = y[val]

train_mean = mean(y_train)
train_mean

val_mean = mean(y_val)
val_mean

# FRQ: The training sample mean is 0.002 and the validation sample mean is -0.005. This tells us that
# the level of unemployment rate in the training sample was positive and the validation set saw a decrease
# in unemployment rate changes. The means are very close to zero and this difference may be negligible. 

# 2.2 Choose Lambda on a Validation Sample
grid = 10^seq(2, -3, length.out = 60)

fit_lasso = glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge = glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation = bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) + 
  geom_line() + scale_x_log10() +               
  labs(title = "Validation RMSE, 1980 - 1989", 
       x = "lambda (log scale)", y = "RMSE", color = NULL) + theme_minimal()

lam_lasso = grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge = grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)


# FRQ: Which value of lambda is chosen for each method? 
# Using the plot produced by the code above, explain what happens to the validation RMSE when lambda is 
# very large and when it is very small. Why does each end of the plot forecast poorly?

# Lasso chose lambda = 0.0126 and Ridge chose lambda = 0.286

# When lambda is small, the RMSE starts out very high for the ridge regression and decreases on a minimum, 
# before rising again as lambda increases. On the lasso regression, when lambda increases, the RMSE decreases
# until it hits a minimum and then plaatues at a point where the RMSE is higher when lambda is close to 0 compared
# to when lambda = 1000. In ridge regression, when lambda increases, the RMSE error does not go above the RMSE when 
# lambda is close to 0. 

# 2.3 Which variables does lasso select?
first = fm_u$date < as.Date("1989-12-01")
b = coef(glmnet(X[first,], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept = tibble(series = rownames(b), beta = b[, 1]) |> 
  filter(series != "(Intercept)", beta != 0) |> 
  arrange(desc(abs(beta)))

kept
nrow(kept)

# FRQ: The lasso kept 19 regressor variables. 
# 1. USTPU trade transport utitlies labor market 
# 2. NDMANEMP non durable goods
# 3. IPMAT Output and income IP Materials
# 4. HOUSTW Housing Starts, West
# 5. CUSR0000SAS Prices: CPI Services 
# Within the top 5 variables, the percentage changes are negative which tracks with what categoryu it 
# is measuring. 4 of them account for production consumption of some material, building, or transportation 
# labor market. The only one that is positive is CUSR0000SAS which represents the CPI of services. If
# we are seeing weaker consumption, then cost of services rising is a reasonable effect. 

# 2.4 The Horse Race 
origins = which(fm_u$date >= as.Date("1989-12-01"))
own = X[, "UNRATE"]

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results

# 2.4a FRQ: 
(2019 - 1989) * 12
unrate_table = unrate_results |> knitr::kable(digits = 4)
unrate_table
# In this horse race we get 360 forecasts produced. The Lasso model performs the 
# best in the RMSE and MAE compared to AR(1) and Ridge. 

# 2.4a  Testing Diabold Marino 
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)
# The DM test concludes that the lasso model is better than the AR(1) model at a 
# statistically significant level. 

# 2.4c 
tibble( date = fm_u$date[origins], n_kept = n_kept) |>
  ggplot(aes(x = date, y = n_kept)) +
  geom_line() +
  labs(title = "Number of Predictors Retained by Lasso",
    x = "Forecast Origin",
    y = "Number of Nonzero Coefficients") + theme_minimal()

# 2.4c. 
# The number of coefficents that lasso uses in the model is not consistent over time. In forecast origin
# 1998 the number of coefficents reached its highest followed by a decrease adn a few spikes in 2009. 
# This points to the fact that lasso may perfer to use more coefficent variables when there are large shocks. 


# 2.5 Sparse vs Dense: housing Starts 
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")


# Housing starts measures the number of new private housings that are being built. Ridge regression 
# in this case can be poor because we have variables like transportation employment that may not be a
# significant contributor to the number of houses being built. Measuring unemployment with ridge regression
# may do slgihtly better as it is a overall economic measure rather than a single sector. Tying this back 
# to dense problems, ridge regression tries to fit every varaible into the model for housing. Lasso only captures 
# the nessesary ones per period and adjust. AR(1) looks at the last period of housing starts to predict the next 
# period's value. If one period is very poor, it may eb a while before a decent turnaround. 