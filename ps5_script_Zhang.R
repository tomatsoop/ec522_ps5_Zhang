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

# FRQ
# The training sample mean is 0.002 and the validation sample mean is -0.005. 
# This tells us that the level of unemployment rate in the training sample was positive 
# and the validation set saw a decrease in unemployment rate changes. The means are very 
# close to zero and this difference may be negligible.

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


# FRQ: 
# Lasso chose lambda = 0.0126 and Ridge chose lambda = 0.286
# 
# When lambda is small, the RMSE starts out very high for the ridge regression and decreases
# on a minimum, before rising again as lambda increases. On the lasso regression, when lambda
# increases, the RMSE decreases until it hits a minimum and then plateaus at a point where the RMSE is
# higher when lambda is close to 0 compared to when lambda = 1000. In ridge regression, when lambda increases,
# the RMSE error does not go above the RMSE when lambda is close to 0.
# 
# High lambdas for both methods will force the coefficients all to 0 effective achieving nothing about the data.

# 2.3 Which variables does lasso select?
first = fm_u$date < as.Date("1989-12-01")
b = coef(glmnet(X[first,], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept = tibble(series = rownames(b), beta = b[, 1]) |> 
  filter(series != "(Intercept)", beta != 0) |> 
  arrange(desc(abs(beta)))

kept
nrow(kept)

# FRQ: 
# The lasso kept 19 regressor variables.
# 
# 1. USTPU trade transport utilities labor market
# 
# 2. NDMANEMP non durable goods
# 
# IPMAT Output and income IP Materials 4. HOUSTW Housing Starts, West
# 
# 5. CUSR0000SAS Prices: CPI Services
# 
# Within the top 5 variables, the percentage changes are negative which tracks with what
# category it is measuring. 4 of them account for production consumption of some material, 
# building, or transportation labor market. The only one that is positive is CUSR0000SAS which 
# represents the CPI of services. If we are seeing weaker consumption, then the cost of services 
# rising is a reasonable effect.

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
# In this horse race we get 360 forecasts produced. 
# The Lasso model performs the best in the RMSE and MAE compared to AR(1) and Ridge.

# 2.4a  Testing Diabold Marino 
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)
# The DM test concludes that the lasso model is better than the AR(1) model at a statistically significant level.

# 2.4c 
lasso_graph = tibble( date = fm_u$date[origins], n_kept = n_kept) |>
  ggplot(aes(x = date, y = n_kept)) +
  geom_line() +
  labs(title = "Number of Predictors Retained by Lasso",
    x = "Forecast Origin",
    y = "Number of Nonzero Coefficients") + theme_minimal()
lasso_graph
# 2.4c. 
# The number of coefficients that lasso uses in the model is not consistent overtime. 
# In forecast origin 1998 the number of coefficients reached its highest followed by a decrease and a 
# few spikes in 2009. This points to the fact that lasso may prefer to use more coefficient variables 
# when there are large shocks.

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

# FRQ:
# Housing starts measures the number of new private houses that are being built. 
# Ridge regression in this case can be poor because we have variables like transportation 
# employment that may not be a significant contributor to the number of houses being built.
# Measuring unemployment with ridge regression may do slightly better as it is an overall economic
# measure rather than a single sector. Tying this back to dense problems, ridge regression tries 
# to fit every variable into the model for housing. Lasso only captures the necessary ones per 
# period and adjusts them. AR(1) looks at the last period of housing starts to predict the next 
# period’s value. If one period is very poor, it may be a while before a decent turnaround.


# Part 3: Trees, Forests, and Boosting: Peak Electricity Demand 
elec = vic_elec |> 
  index_by(Date = as_date(Time)) |> 
  summarise(Peak = max(Demand) /1e3,
            Temp = max(Temperature), 
            Holiday = any(Holiday))|>
  mutate(Day = wday(Date, label = TRUE), 
         Lag1 = lag(Peak, 1), 
         Lag7 = lag(Peak, 7), 
         TempLag1 = lag(Temp, 1)) |> 
  filter(!is.na(Lag7)) |> as_tibble()

temp_peak = ggplot(elec, aes(x = Temp, y = Peak)) + geom_point() + 
  labs(title = "Peak Electricity Demand vs Temperature", x = "Temperature (C)", y = "Peak Electricity Demand (MW)") + theme_minimal()

# 3.1b FRQ:
# Plotting temperature on peak electricity use, we see higher density when temperature is colder
# but clusters around the lower end of peak electricity use. When temperature is hotter, there is 
# generally higher energy demand. This pattern is representative of higher overall energy demand when 
# temperature is hotter and lower but more frequent energy demand when temperature is colder.

# 3.2 Tune Boosting on Validation Sample 
features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]
best

# FRQ:
# The tuning parameter tries out 12 different combinations of depth and eta. 
# The chosen parameters was at depth = 2, eta = 0.3 and 100 rounds of tree corrections. 
# Deeper trees generally perform worse than shallower trees.

# 3.3 The Horse Race 
test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy_table = elec_accuracy(elec_fc)|> arrange(desc(RMSE))|> knitr::kable(digits = 4)
elec_accuracy_table

# 3.3a FRQ
# The table shows that the results are similar to what we found in terms of accuracy. 
# In this model however, boosting did better than quadratic and random forest.

max(elec$Peak[year(elec$Date) <= 2013])
elec_max = elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))

# 3.3b FRQ
# Quadratic tends to do better followed by boosting then random forest. 
# If we are trying to forecast demand of electricity, the point forecast is optimal either on 
# or above the actual demand of electricity. Random forests are good at extrapolating what is
# already present but it falls short on future data where it may be different from the training set.
# Boosting, like random forest, fails to capture future trends by sequentially using the data from 
# the last tree and subsetting that to decrease the error. Quadratic here works well because it captures 
# the overall trend of the demand as well as predicting parameters in the case that it goes beyond the training set.




# 3.4 Feature Engineering: Yesterday's Temperature
features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)

# Quadratic lagged on temperature still does better than the boosting model. 
# While the boosting model works with the previous tree to learn from the errors, it fails
# to capture the overall additional effect for demand of energy. In this example, model fit 
# is important rather than model complexity. Trends that vary on a day to day may benefit
# from a more flexible model. More complex models may be generalized but they are generally
# more rigid and may produce larger errors.

# Part 4: Forecasting Recessions at short and long horizon 

ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

# 4.2 The Horse Race at Horizon h

rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

# 4.3 Brier Scores and AUC
score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score_fc_3 = score(rec_fc_3)|> knitr::kable(digits = 4)
score_fc_12 = score(rec_fc_12)|> knitr::kable(digits = 4)

score_fc_3
score_fc_12
# 4.3a FRQ 
# If we are referencing the AUC curve, then we generally want our values to be closer to 1. 
# As for the 3 month forecast, the logit unemployment model is better with a Brier score of 0.0819. 
# For the 12 month forecast, the logit term model performs better with a Brier score of 0.843.
# 
# Unemployment is typically a fluctuation within people, the trends have a shorter turnaround 
# time where two recessions of persistent decline in GDP signals a recession. A 3 month lag for
# unemployment stats is a reasonable short term indicator of downturns.
# 
# The 10 year treasury bond is representative of a longer economic indicator. Generally the first 
# signs of stress within the economy can be signaled by the overall growth pattern of the treasury bonds.
# Financing and planning ahead generally falls on the company’s short health, eventually trickling down to 
# household effects such as unemployment.

# 4.3b
# Random forest generally performs worse than the logit models. Random forests depends on a 
# persistent and large sample of data sets to perform classification, in this case recession or not. 
# In this sample set, we are given only 6 occurrences of an actual recession to classify. Logit models
# perform better as they apply, calculate the probability given the data at event, and are able to classify 
# recession given an information set instead of having to train and learn from the data independently.

# 4.4 A closer look at the short horizon
# 4.4a

recession_plot = rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()

recession_plot

# FRQ:
# The logit model gives us the probability of a recession 3 months ahead of time. When
# we are approaching the probability recession, the logit model forecasts reducing of 
# probability of a recession.  What this tells us is that, recessions given a 3 month 
# ahead, may be inevitable.vA policy maker can see the increase in probability and take
# the first step of reducing panic or take preventative measures to ensure it doesn't 
# completely spiral. This can signal more defensive positioning from the Feds or for 
# consumers to stock up.


# 4.4b ROC curve 

roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc = rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y))
# FRQ
# For the 3 months horizon forecast of recession probability, the group that is calibrated at 
# (0.4,1] has overforcasted by almost 20% probability. The group that underforecasted was 90.2, 0.4]
# where it under predicted by 16.9% probability of having a recession. The forecasts are not well
# calibrated as a group however some interval between 0.1 and 0.4  may help.

# 4.4c 
rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))
# FRQ
# The true positive rate tells us that of all the recessions that did occur, we correctly identified 
# 49% of the occurrences. The false positive rate tells us that among all the times that a recession 
# did not occur, we falsely identified 5.82% of the occurrences as a recession.
# 
# If a missed recession is more costly, then we should lower the threshold by 25%. This lowers the 
# threshold at which we say a recession will occur and capture more True indicators and lower the false
# negative rates, while accepting higher false positive rates.

# Reflection:
#   
# Looking at the unemployment forecast, when we have several variables, lasso regressions are generally beneficial
# in reducing the number of parameters as well as the interpretability benefit. When we forecasted electricity demand,
# a simple quadratic model reported better results than complex models like boosting or random forest. Because Electricity 
# demand is a high frequency series, a more generalizable model does better than a highly flexible model. 
# 
# When we forecasted recessions, logit models did better than random forest models. Logit in this case utilized probability 
# data on a log regression based on different data with very infrequent occurrences to train on, which is ineffective for random forests. 
# 
# Each method of machine learning requires a specific threshold for a successful forecast. Considerations for choosing 
# Simple vs complex models require consideration of how much data you have and how interpretable you want the inference to be.
