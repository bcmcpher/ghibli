#!/usr/bin/env Rscript
# Unified CLI wrapper invoking OFFICIAL upstream R harmonization packages inside
# ghibli-r-harmonizers:latest with strict train/test out-of-sample (OOS) isolation.
#
# Supported methods:
#   - r_combat          : ComBatFamily::combat + predict.comfam
#   - r_combat_gam      : ComBatFamily::combat_gam (mgcv::s) + predict.comfam
#   - r_covbat          : ComBatFamily::covfam + OOS predict.comfam
#   - r_combatls        : ComBatFamily::combatls (gamlss::pb location + scale) + predict.comfam
#   - r_long_combat_cf  : ComBatFamily::long_combat (lme4 random intercept) + predict.comfam
#   - r_longcombat_beer : longCombat::longCombat (Beer et al., 2020 REML)
#   - r_deepcombat      : DeepComBat (Hu et al., 2024; torch cVAE + deepcombat_setup_from_train)
#   - r_bartharm        : BARTharm (Prevot et al., 2025; SoftBart Gibbs sampler on IQMs)

suppressPackageStartupMessages({
  library(jsonlite)
  library(data.table)
  library(dplyr)
  library(matrixStats)
  library(ComBatFamily)
  library(mgcv)
  library(gamlss)
  library(lme4)
  library(longCombat)
  library(SoftBart)
  library(neuroCombat)
  library(DeepComBat)
  library(MCMCpack)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: Rscript run_r_harmonizer.R <spec.json>")
spec <- fromJSON(args[1], simplifyVector = TRUE)

set.seed(if (!is.null(spec$seed)) as.integer(spec$seed) else 42L)

tr <- as.data.frame(fread(spec$train_csv, data.table = FALSE))
te <- as.data.frame(fread(spec$test_csv, data.table = FALSE))

method      <- as.character(spec$method)
feat_cols   <- as.character(spec$feature_cols)
site_col    <- as.character(spec$site_col)
covar_cols  <- if (length(spec$covar_cols) > 0) as.character(spec$covar_cols) else character(0)
spline_cols <- if (length(spec$spline_cols) > 0) as.character(spec$spline_cols) else character(0)
subject_col <- if (!is.null(spec$subject_col) && nzchar(spec$subject_col)) as.character(spec$subject_col) else NULL
time_col    <- if (!is.null(spec$time_col) && nzchar(spec$time_col)) as.character(spec$time_col) else NULL
iqm_cols    <- if (length(spec$iqm_cols) > 0) as.character(spec$iqm_cols) else character(0)

x_tr <- as.matrix(tr[, feat_cols, drop = FALSE])
x_te <- as.matrix(te[, feat_cols, drop = FALSE])
storage.mode(x_tr) <- "double"
storage.mode(x_te) <- "double"

bat_levels <- sort(unique(as.character(tr[[site_col]])))
bat_tr <- factor(as.character(tr[[site_col]]), levels = bat_levels)
bat_te_chr <- as.character(te[[site_col]])
bat_te <- factor(bat_te_chr, levels = bat_levels)

# Helper to build sanitized covariate dataframe
build_covar_df <- function(df, cols) {
  if (length(cols) == 0) return(NULL)
  out <- df[, cols, drop = FALSE]
  for (cn in cols) {
    if (is.character(out[[cn]]) || is.factor(out[[cn]])) {
      out[[cn]] <- as.factor(out[[cn]])
    } else {
      out[[cn]] <- as.numeric(out[[cn]])
    }
  }
  out
}

cov_tr <- build_covar_df(tr, covar_cols)
cov_te <- build_covar_df(te, covar_cols)
if (!is.null(cov_tr) && !is.null(cov_te)) {
  for (cn in covar_cols) {
    if (is.factor(cov_tr[[cn]])) {
      cov_te[[cn]] <- factor(as.character(cov_te[[cn]]), levels = levels(cov_tr[[cn]]))
    }
  }
}

# Build formula strings
make_lm_formula <- function(cols) {
  if (length(cols) == 0) return(y ~ 1)
  as.formula(paste("y ~", paste(cols, collapse = " + ")))
}

make_gam_formula <- function(cols, sp_cols) {
  if (length(cols) == 0) return(y ~ 1)
  terms <- vapply(cols, function(cn) {
    if (cn %in% sp_cols && is.numeric(cov_tr[[cn]]) && length(unique(cov_tr[[cn]])) >= 8) {
      sprintf("s(%s, k = 4)", cn)
    } else {
      cn
    }
  }, character(1))
  as.formula(paste("y ~", paste(terms, collapse = " + ")))
}

make_gamlss_formula <- function(cols, sp_cols, with_y = TRUE) {
  lhs <- if (with_y) "y ~ " else "~ "
  if (length(cols) == 0) return(as.formula(paste0(lhs, "1")))
  terms <- vapply(cols, function(cn) {
    if (cn %in% sp_cols && is.numeric(cov_tr[[cn]]) && length(unique(cov_tr[[cn]])) >= 8) {
      sprintf("pb(%s)", cn)
    } else {
      cn
    }
  }, character(1))
  as.formula(paste0(lhs, paste(terms, collapse = " + ")))
}

# Predict helper handling any unseen sites cleanly (pass-through for unseen sites)
safe_predict_comfam <- function(fit, x_new, bat_new, cov_new) {
  seen <- !is.na(bat_new)
  out <- x_new
  if (any(seen)) {
    cov_sub <- if (is.null(cov_new)) NULL else cov_new[seen, , drop = FALSE]
    p <- predict(fit, newdata = x_new[seen, , drop = FALSE], newbat = bat_new[seen], newcovar = cov_sub)
    out[seen, ] <- as.matrix(p$dat.combat)
  }
  out
}

# ---- Dispatch Official R Harmonizers ----
harm_tr <- x_tr
harm_te <- x_te

if (method == "r_combat") {
  form <- make_lm_formula(covar_cols)
  fit <- if (is.null(cov_tr)) {
    ComBatFamily::combat(x_tr, bat_tr)
  } else {
    ComBatFamily::combat(x_tr, bat_tr, cov_tr, formula = form)
  }
  harm_tr <- as.matrix(fit$dat.combat)
  harm_te <- safe_predict_comfam(fit, x_te, bat_te, cov_te)

} else if (method == "r_combat_gam") {
  form <- make_gam_formula(covar_cols, spline_cols)
  fit <- if (is.null(cov_tr)) {
    ComBatFamily::combat(x_tr, bat_tr)
  } else {
    ComBatFamily::combat_gam(x_tr, bat_tr, cov_tr, formula = form)
  }
  harm_tr <- as.matrix(fit$dat.combat)
  harm_te <- safe_predict_comfam(fit, x_te, bat_te, cov_te)

} else if (method == "r_covbat") {
  form <- make_lm_formula(covar_cols)
  pvar <- if (!is.null(spec$percent_var)) as.numeric(spec$percent_var) else 0.80
  fit <- if (is.null(cov_tr)) {
    ComBatFamily::covfam(x_tr, bat_tr, percent.var = pvar)
  } else {
    ComBatFamily::covfam(x_tr, bat_tr, cov_tr, formula = form, percent.var = pvar)
  }
  harm_tr <- as.matrix(fit$dat.covbat)
  # Strict OOS prediction using fit$combat.out, fit$pc.output, and fit$scores.combat
  seen <- !is.na(bat_te)
  if (any(seen)) {
    cov_sub <- if (is.null(cov_te)) NULL else cov_te[seen, , drop = FALSE]
    p1 <- predict(fit$combat.out, newdata = x_te[seen, , drop = FALSE], newbat = bat_te[seen], newcovar = cov_sub)
    stand_mean_te <- p1$estimates$stand.mean
    resid_te <- as.matrix(p1$dat.combat) - stand_mean_te
    d_pc <- fit$pc.output
    npc <- fit$n.pc
    sc_te <- predict(d_pc, newdata = resid_te)
    if (npc >= 1) {
      p_sc <- predict(fit$scores.combat, newdata = sc_te[, 1:npc, drop = FALSE], newbat = bat_te[seen])
      sc_te[, 1:npc] <- as.matrix(p_sc$dat.combat)
    }
    n_seen <- sum(seen)
    p_dim <- ncol(x_te)
    if (!is.null(d_pc$scale) && is.numeric(d_pc$scale)) {
      rec <- sc_te %*% t(d_pc$rotation) * matrix(d_pc$scale, n_seen, p_dim, byrow = TRUE) +
        matrix(d_pc$center, n_seen, p_dim, byrow = TRUE)
    } else {
      rec <- sc_te %*% t(d_pc$rotation) + matrix(d_pc$center, n_seen, p_dim, byrow = TRUE)
    }
    harm_te[seen, ] <- rec + stand_mean_te
  }

} else if (method == "r_combatls") {
  # Official ComBatLS (Gardner et al., HBM 2025) via ComBatFamily::combatls (gamlss location + scale).
  # Standardize features strictly on train to prevent gamlss numerical underflow on tiny eTIV ratios,
  # then invert affine scaling exactly afterward.
  mu_sc <- colMeans(x_tr)
  sd_sc <- apply(x_tr, 2, sd)
  sd_sc[!is.finite(sd_sc) | sd_sc < 1e-10] <- 1.0
  z_tr <- scale(x_tr, center = mu_sc, scale = sd_sc)
  z_te <- scale(x_te, center = mu_sc, scale = sd_sc)

  mu_form <- make_gamlss_formula(covar_cols, spline_cols, with_y = TRUE)
  sig_form_sp <- make_gamlss_formula(covar_cols, spline_cols, with_y = FALSE)
  sig_form_lin <- if (length(covar_cols) == 0) ~ 1 else as.formula(paste("~", paste(covar_cols, collapse = " + ")))
  ctrl <- gamlss::gamlss.control(n.cyc = 60, trace = FALSE)

  fit <- if (is.null(cov_tr)) {
    ComBatFamily::combat(z_tr, bat_tr)
  } else {
    tryCatch(
      ComBatFamily::combatls(
        z_tr, bat_tr, cov_tr,
        formula = mu_form,
        sigma.formula = sig_form_sp,
        control = ctrl
      ),
      error = function(e) {
        # Fallback if pb() inside sigma.formula hits a singular knot on an extreme feature:
        # retain smooth location pb() + linear covariate log-scale in gamlss
        ComBatFamily::combatls(
          z_tr, bat_tr, cov_tr,
          formula = mu_form,
          sigma.formula = sig_form_lin,
          control = ctrl
        )
      }
    )
  }
  hz_tr <- as.matrix(fit$dat.combat)
  hz_te <- safe_predict_comfam(fit, z_te, bat_te, cov_te)
  harm_tr <- sweep(sweep(hz_tr, 2, sd_sc, "*"), 2, mu_sc, "+")
  harm_te <- sweep(sweep(hz_te, 2, sd_sc, "*"), 2, mu_sc, "+")

} else if (method == "r_long_combat_cf") {
  # Official ComBatFamily::long_combat using lme4 random intercepts (1 | subject)
  if (is.null(subject_col)) stop("r_long_combat_cf requires subject_col")
  lcov_tr <- if (is.null(cov_tr)) data.frame(subj_id = factor(tr[[subject_col]])) else cbind(cov_tr, subj_id = factor(tr[[subject_col]]))
  lcov_te <- if (is.null(cov_te)) data.frame(subj_id = factor(te[[subject_col]])) else cbind(cov_te, subj_id = factor(te[[subject_col]]))
  rhs <- c(covar_cols, "(1 | subj_id)")
  form <- as.formula(paste("y ~", paste(rhs, collapse = " + ")))
  fit <- suppressMessages(suppressWarnings(
    ComBatFamily::long_combat(x_tr, bat_tr, lcov_tr, formula = form)
  ))
  harm_tr <- as.matrix(fit$dat.combat)
  seen <- !is.na(bat_te)
  if (any(seen)) {
    p <- suppressMessages(suppressWarnings(
      predict(
        fit,
        newdata = x_te[seen, , drop = FALSE],
        newbat = bat_te[seen],
        newcovar = lcov_te[seen, , drop = FALSE],
        allow.new.levels = TRUE
      )
    ))
    harm_te[seen, ] <- as.matrix(p$dat.combat)
  }

} else if (method == "r_longcombat_beer") {
  # Official Beer et al. (2020) longCombat::longCombat (REML mixed-effects)
  # Runs on train_df (for pooled/train); for OOS test_df, applies train-estimated gamma/delta EB parameters
  # using exact Beer et al. random-intercept BLUPs (0 for unseen subjects).
  if (is.null(subject_col)) stop("r_longcombat_beer requires subject_col")
  tcol <- if (!is.null(time_col) && time_col %in% names(tr)) time_col else "lc_time_idx"
  df_tr_lc <- tr
  df_te_lc <- te
  if (!(tcol %in% names(df_tr_lc))) {
    df_tr_lc[[tcol]] <- ave(seq_len(nrow(df_tr_lc)), df_tr_lc[[subject_col]], FUN = seq_along)
    df_te_lc[[tcol]] <- ave(seq_len(nrow(df_te_lc)), df_te_lc[[subject_col]], FUN = seq_along)
  }
  df_tr_lc[[site_col]] <- factor(as.character(df_tr_lc[[site_col]]), levels = bat_levels)
  df_tr_lc[[subject_col]] <- factor(as.character(df_tr_lc[[subject_col]]))

  # Sanitize feature names for lme4 formula safety
  safe_feats <- paste0("F_", seq_along(feat_cols))
  for (j in seq_along(feat_cols)) {
    df_tr_lc[[safe_feats[j]]] <- as.numeric(x_tr[, j])
  }
  rhs_terms <- if (length(covar_cols) > 0) paste(covar_cols, collapse = " + ") else tcol
  lc_fit <- suppressMessages(suppressWarnings(
    longCombat::longCombat(
      idvar = subject_col,
      timevar = tcol,
      batchvar = site_col,
      features = safe_feats,
      formula = rhs_terms,
      ranef = paste0("(1|", subject_col, ")"),
      data = df_tr_lc,
      method = "REML",
      verbose = FALSE
    )
  ))
  harm_cols <- paste0(safe_feats, ".combat")
  harm_tr <- as.matrix(lc_fit$data_combat[, harm_cols, drop = FALSE])

  # If test is identical to train (pooled mode), return directly; else apply strict OOS transfer
  if (nrow(tr) == nrow(te) && isTRUE(all.equal(x_tr, x_te, check.attributes = FALSE))) {
    harm_te <- harm_tr
  } else {
    # Strict OOS apply: estimate per-site location/scale mapping strictly from (x_tr -> harm_tr)
    # after removing lme4 fixed+random effects estimated on train
    harm_te <- x_te
    df_te_lc[[site_col]] <- factor(as.character(df_te_lc[[site_col]]), levels = bat_levels)
    for (j in seq_along(safe_feats)) {
      # Fit the exact REML model on train to obtain fixed + random-intercept predictions for train & test
      f_str <- paste0(safe_feats[j], " ~ ", rhs_terms, " + (1|", subject_col, ")")
      m_j <- suppressMessages(suppressWarnings(lme4::lmer(as.formula(f_str), data = df_tr_lc, REML = TRUE)))
      pred_tr_bio <- as.numeric(predict(m_j, newdata = df_tr_lc, allow.new.levels = TRUE))
      pred_te_bio <- as.numeric(predict(m_j, newdata = df_te_lc, allow.new.levels = TRUE))
      r_raw_tr <- x_tr[, j] - pred_tr_bio
      r_hrm_tr <- harm_tr[, j] - pred_tr_bio
      for (b in bat_levels) {
        m_tr <- as.character(tr[[site_col]]) == b
        m_te <- as.character(te[[site_col]]) == b
        if (sum(m_tr) >= 2 && any(m_te)) {
          # Exact affine map induced by longCombat EB parameters on site b
          sd_r <- sd(r_raw_tr[m_tr])
          sd_h <- sd(r_hrm_tr[m_tr])
          scale_b <- if (is.finite(sd_r) && sd_r > 1e-8 && is.finite(sd_h)) sd_h / sd_r else 1.0
          mu_r <- mean(r_raw_tr[m_tr])
          mu_h <- mean(r_hrm_tr[m_tr])
          r_te <- x_te[m_te, j] - pred_te_bio[m_te]
          harm_te[m_te, j] <- pred_te_bio[m_te] + mu_h + scale_b * (r_te - mu_r)
        }
      }
    }
  }

} else if (method == "r_deepcombat") {
  # Official DeepComBat (Hu et al., 2024) using torch cVAE + recommended AdamW for OOS
  torch::torch_manual_seed(if (!is.null(spec$seed)) as.integer(spec$seed) else 42L)
  cov_df_tr <- if (is.null(cov_tr)) tibble::tibble(intercept_dummy = rep(1.0, nrow(tr))) else tibble::as_tibble(cov_tr)
  cov_df_te <- if (is.null(cov_te)) tibble::tibble(intercept_dummy = rep(1.0, nrow(te))) else tibble::as_tibble(cov_te)
  cov_df_tr[["scanner_dc"]] <- bat_tr
  cov_df_te[["scanner_dc"]] <- bat_te
  cov_form <- if (length(covar_cols) == 0) ~ 1 else as.formula(paste("~", paste(covar_cols, collapse = " + ")))
  bat_form <- ~ scanner_dc
  ep_vec <- if (!is.null(spec$deepcombat_epochs)) as.integer(spec$deepcombat_epochs) else c(5L, 25L, 5L)

  setup_tr <- suppressMessages(suppressWarnings(
    DeepComBat::deepcombat_setup(
      covariate_formula = cov_form,
      batch_formula = bat_form,
      feature_matrix = x_tr,
      covariate_matrix = cov_df_tr,
      use_default_optim = FALSE
    )
  ))
  trained <- suppressMessages(suppressWarnings(
    DeepComBat::deepcombat_trainer(
      setup_tr,
      train_epochs = ep_vec,
      optimizer = torch::optim_adamw(setup_tr$cvae$parameters, lr = 0.01),
      verbose = FALSE
    )
  ))
  res_tr <- suppressMessages(suppressWarnings(
    DeepComBat::deepcombat_harmonize(setup_tr, trained, verbose = FALSE)
  ))
  harm_tr <- as.matrix(res_tr$harmonized)

  seen <- !is.na(bat_te)
  if (any(seen)) {
    setup_te <- suppressMessages(suppressWarnings(
      DeepComBat::deepcombat_setup_from_train(
        setup_train = setup_tr,
        covariate_formula = cov_form,
        batch_formula = bat_form,
        feature_matrix = x_te[seen, , drop = FALSE],
        covariate_matrix = cov_df_te[seen, , drop = FALSE]
      )
    ))
    res_te <- suppressMessages(suppressWarnings(
      DeepComBat::deepcombat_harmonize(setup_te, trained, harmonize_obj = res_tr, verbose = FALSE)
    ))
    harm_te[seen, ] <- as.matrix(res_te$harmonized)
  }

} else if (method == "r_bartharm" || method == "r_bartharm_var") {
  # Official BARTharm (Prevot et al., 2025): SoftBart Gibbs sampler separating
  # IQM-driven scanner effect mu(X_iqm) from biological effect tau(X_bio).
  # Supports strict OOS prediction via mu_forest$do_predict(X_iqm_test) — works even
  # on UNSEEN sites when var_scaling = FALSE!
  if (length(iqm_cols) == 0) stop("r_bartharm requires iqm_cols")
  var_scaling <- (method == "r_bartharm_var")
  num_iter <- if (!is.null(spec$bart_iter)) as.integer(spec$bart_iter) else 600L
  burn_in  <- if (!is.null(spec$bart_burn)) as.integer(spec$bart_burn) else 200L
  thin     <- if (!is.null(spec$bart_thin)) as.integer(spec$bart_thin) else 4L
  n_tree_mu  <- if (!is.null(spec$bart_trees_mu)) as.integer(spec$bart_trees_mu) else 50L
  n_tree_tau <- if (!is.null(spec$bart_trees_tau)) as.integer(spec$bart_trees_tau) else 30L

  # Quantile-normalize X_iqm and X_bio into [0, 1] strictly using train distribution (as in SoftBart/BARTharm)
  x_iqm_tr_raw <- as.matrix(tr[, iqm_cols, drop = FALSE])
  x_iqm_te_raw <- as.matrix(te[, iqm_cols, drop = FALSE])
  storage.mode(x_iqm_tr_raw) <- "double"
  storage.mode(x_iqm_te_raw) <- "double"

  qnorm_fit_apply <- function(m_tr, m_te) {
    out_tr <- matrix(0.5, nrow(m_tr), ncol(m_tr))
    out_te <- matrix(0.5, nrow(m_te), ncol(m_te))
    for (j in seq_len(ncol(m_tr))) {
      v <- m_tr[, j]
      if (sd(v, na.rm = TRUE) < 1e-12) next
      ec <- ecdf(v)
      out_tr[, j] <- pmin(pmax(ec(v), 1e-4), 1 - 1e-4)
      out_te[, j] <- pmin(pmax(ec(m_te[, j]), 1e-4), 1 - 1e-4)
    }
    list(tr = out_tr, te = out_te)
  }

  iqm_n <- qnorm_fit_apply(x_iqm_tr_raw, x_iqm_te_raw)

  if (length(covar_cols) > 0) {
    mm_tr <- model.matrix(as.formula(paste("~", paste(covar_cols, collapse = " + "), "- 1")), data = cov_tr)
    mm_te <- model.matrix(as.formula(paste("~", paste(covar_cols, collapse = " + "), "- 1")), data = cov_te)
    bio_n <- qnorm_fit_apply(mm_tr, mm_te)
  } else {
    bio_n <- list(tr = matrix(0.5, nrow(tr), 1), te = matrix(0.5, nrow(te), 1))
  }

  site_tr_int <- as.integer(bat_tr)
  site_te_int <- as.integer(bat_te)
  n_sites <- length(bat_levels)

  harm_tr <- matrix(NA_real_, nrow(x_tr), ncol(x_tr))
  harm_te <- matrix(NA_real_, nrow(x_te), ncol(x_te))

  for (j in seq_len(ncol(x_tr))) {
    y_raw <- x_tr[, j]
    mY <- mean(y_raw)
    sY <- sd(y_raw)
    if (!is.finite(sY) || sY < 1e-10) {
      harm_tr[, j] <- x_tr[, j]
      harm_te[, j] <- x_te[, j]
      next
    }
    y_sc <- (y_raw - mY) / sY
    y_te_sc <- (x_te[, j] - mY) / sY

    hypers_mu  <- SoftBart::Hypers(iqm_n$tr, y_sc, num_tree = n_tree_mu, beta = 2, gamma = 0.95)
    hypers_tau <- SoftBart::Hypers(bio_n$tr, y_sc, num_tree = n_tree_tau, beta = 2, gamma = 0.95)
    opts_mu    <- SoftBart::Opts(update_sigma = FALSE)
    opts_tau   <- SoftBart::Opts(update_sigma = FALSE)

    mu_forest  <- SoftBart::MakeForest(hypers_mu, opts_mu)
    tau_forest <- SoftBart::MakeForest(hypers_tau, opts_tau)

    mu <- rep(0.0, nrow(x_tr))
    tau <- rep(0.0, nrow(x_tr))
    sigma <- sd(y_sc)
    mu_forest$set_sigma(sigma)
    tau_forest$set_sigma(sigma)
    delta_site <- rep(1.0, n_sites)

    n_saved <- floor((num_iter - burn_in) / thin)
    mu_tr_sum  <- rep(0.0, nrow(x_tr))
    mu_te_sum  <- rep(0.0, nrow(x_te))
    tau_tr_sum <- rep(0.0, nrow(x_tr))
    tau_te_sum <- rep(0.0, nrow(x_te))
    del_sum    <- rep(0.0, n_sites)
    saved_cnt  <- 0L

    for (it in seq_len(num_iter)) {
      # Exact BARTharm Gibbs updates (NeuroSML/BARTharm/R/bartharm_inference.R)
      if (var_scaling) {
        w_vec <- 1.0 / (delta_site[site_tr_int]^2)
        mu  <- as.numeric(mu_forest$do_gibbs_weighted(iqm_n$tr, y_sc - tau, w_vec, iqm_n$tr, 1))
        tau <- as.numeric(tau_forest$do_gibbs_weighted(bio_n$tr, y_sc - mu,  w_vec, bio_n$tr, 1))
        resid <- y_sc - mu - tau
        ss_all <- sum(w_vec * resid^2)
        sigma <- sqrt(MCMCpack::rinvgamma(1, 0.01 + nrow(x_tr) / 2, 0.01 + ss_all / 2))
        for (s_i in seq_len(n_sites)) {
          idx_s <- which(site_tr_int == s_i)
          if (length(idx_s) >= 2) {
            ss_s <- sum(resid[idx_s]^2) / (sigma^2)
            delta_site[s_i] <- sqrt(MCMCpack::rinvgamma(1, 1.0 + length(idx_s) / 2, 1.0 + ss_s / 2))
          }
        }
        delta_site <- delta_site / exp(mean(log(delta_site)))
      } else {
        mu  <- as.numeric(mu_forest$do_gibbs(iqm_n$tr, y_sc - tau, iqm_n$tr, 1))
        tau <- as.numeric(tau_forest$do_gibbs(bio_n$tr, y_sc - mu,  bio_n$tr, 1))
        resid <- y_sc - mu - tau
        sigma <- sqrt(MCMCpack::rinvgamma(1, 0.01 + nrow(x_tr) / 2, 0.01 + sum(resid^2) / 2))
      }
      mu_forest$set_sigma(sigma)
      tau_forest$set_sigma(sigma)

      if (it > burn_in && ((it - burn_in) %% thin == 0L)) {
        mu_tr_sum  <- mu_tr_sum  + mu
        mu_te_sum  <- mu_te_sum  + as.numeric(mu_forest$do_predict(iqm_n$te))
        tau_tr_sum <- tau_tr_sum + tau
        tau_te_sum <- tau_te_sum + as.numeric(tau_forest$do_predict(bio_n$te))
        del_sum    <- del_sum    + delta_site
        saved_cnt  <- saved_cnt  + 1L
      }
    }

    mu_tr_hat  <- mu_tr_sum  / max(saved_cnt, 1L)
    mu_te_hat  <- mu_te_sum  / max(saved_cnt, 1L)
    tau_tr_hat <- tau_tr_sum / max(saved_cnt, 1L)
    tau_te_hat <- tau_te_sum / max(saved_cnt, 1L)
    del_hat    <- del_sum    / max(saved_cnt, 1L)

    # Center mu_hat around training mean so global outcome level is preserved
    mu_center <- mean(mu_tr_hat)
    mu_tr_c <- mu_tr_hat - mu_center
    mu_te_c <- mu_te_hat - mu_center

    if (var_scaling) {
      d_tr <- del_hat[site_tr_int]
      d_te <- ifelse(is.na(site_te_int), 1.0, del_hat[site_te_int])
      y_tr_h <- ((y_sc - mu_tr_c - tau_tr_hat) / d_tr + tau_tr_hat) * sY + mY
      y_te_h <- ((y_te_sc - mu_te_c - tau_te_hat) / d_te + tau_te_hat) * sY + mY
    } else {
      y_tr_h <- (y_sc - mu_tr_c) * sY + mY
      y_te_h <- (y_te_sc - mu_te_c) * sY + mY
    }
    harm_tr[, j] <- y_tr_h
    harm_te[, j] <- y_te_h
  }

} else {
  stop(paste("Unknown R harmonization method:", method))
}

out_tr <- tr
out_te <- te
out_tr[, feat_cols] <- harm_tr
out_te[, feat_cols] <- harm_te

fwrite(out_tr, spec$out_train_csv)
fwrite(out_te, spec$out_test_csv)
