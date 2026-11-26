library(tidyverse)
library(ggrepel)
library(scales)
library(patchwork)
library(tidytext)
library(grid)

setwd('../../OPSIS/Data/')

###-----------------------------------------------------------###
### SHARED SETTINGS ###
###-----------------------------------------------------------###

diet_levels  <- c("BMK", "FLX", "PSC", "VEG", "VGN")
diet_cols    <- c(BMK = "#CC3311", FLX = "#EE7733", PSC = "#0077BB", VEG = "#33BBEE", VGN = "#117733")

# trade scenarios: lib_scn codes as written by the notebook, and how they are labelled
lib_levels   <- c("low", "med", "high")
lib_short    <- c(low = "High", med = "Medium", high = "Low")                          # "Trade constraints: ..."
lib_labels   <- c(low = "High-constraint", med = "Medium-constraint", high = "Low-constraint")
lib_shapes   <- c(low = 16, med = 15, high = 17)
lib_cols     <- c(low = "#9ecae1", med = "#4292c6", high = "#08519c")                 # lighter = more constrained

fg_order     <- c("Grains", "Roots and tubers", "Fruits and vegetables", "Soybeans",
                  "Legumes, nuts and seeds", "Oilcrops and sugar crops")
region_order <- c("CNE", "EAP", "EUR", "LAC", "MEN", "NAM", "SAS", "SSA")

GLOBAL_LIBS  <- lib_levels      # trade rows in the global-aggregates figure; e.g. c("low", "high") for a compact version
KEY_COUNTRIES <- c("IND", "CHM", "USA", "RUS", "UKR")


###-----------------------------------------------------------###
### GLOBAL AGGREGATES ###
###-----------------------------------------------------------###

df <- read_csv("fig_data/global_agg.csv", show_col_types = FALSE) %>%
  filter(diet_scn %in% diet_levels) %>%
  mutate(
    RCP        = sprintf("%.1f", RCP),
    food_group = factor(food_group, levels = fg_order),
    diet_scn   = factor(diet_scn, levels = diet_levels),
    plot_value = if_else(metric == "fraction_trade", value * 100, value)
  )

base_theme <- theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(), legend.title = element_blank())

# Row strip (centered horizontally)
row_strip <- function(txt) {
  ggplot() + theme_void() +
    annotate("text", x = 0.5, y = 0.5, label = txt, hjust = 0.5, vjust = 0.25, size = 3.5) +
    theme(plot.margin = margin(0, 0, 3, 0))
}

# Group title
group_title <- function(txt) {
  ggplot() + theme_void() + labs(title = txt) +
    theme(plot.title = element_text(size = 13, face = "bold", hjust = -0.05), plot.margin = margin(4, 0, 0, 0))
}

# One panel
mk_panel <- function(dat, ylab = NULL, xlab = NULL, ylim = NULL,
                     show_xticks = TRUE, show_yticks = TRUE,
                     show_color_legend = FALSE, show_shape_legend = FALSE, y_ticks = 4) {
  y_breaks <- scales::pretty_breaks(n = y_ticks)
  p <- ggplot(dat, aes(x = year, y = plot_value, color = diet_scn, shape = factor(RCP),
                       group = interaction(diet_scn, RCP))) +
    geom_line(linewidth = 0.5) +
    geom_point(size = 2.5) +
    scale_color_manual(values = diet_cols) +
    scale_shape_manual(values = c(`2.6` = 16, `7.0` = 17)) +
    labs(x = xlab, y = ylab) +
    base_theme +
    theme(
      axis.text.x  = if (show_xticks) element_text() else element_blank(),
      axis.ticks.x = if (show_xticks) element_line() else element_blank(),
      axis.text.y  = if (show_yticks) element_text() else element_blank(),
      axis.ticks.y = if (show_yticks) element_line() else element_blank()
    )
  if (is.null(ylim)) {
    p <- p + scale_y_continuous(breaks = y_breaks)
  } else {
    p <- p + scale_y_continuous(limits = ylim, breaks = y_breaks, expand = expansion(mult = c(0.02, 0.05)))
  }
  if (!show_color_legend) p <- p + guides(color = "none")
  if (!show_shape_legend) p <- p + guides(shape = "none")
  p
}

# One food group: a row of (production | fraction traded) per trade scenario; legends only on the first group
build_group_block <- function(g, show_legend = FALSE, libs = GLOBAL_LIBS) {
  g_dat     <- df %>% filter(food_group == g)
  ylim_dem  <- range(g_dat$plot_value[g_dat$metric == "demand"], na.rm = TRUE)
  ylim_frac <- range(g_dat$plot_value[g_dat$metric == "fraction_trade"], na.rm = TRUE)

  rows <- list(group_title(as.character(g)))
  for (i in seq_along(libs)) {
    last <- i == length(libs)
    d <- g_dat %>% filter(lib_scn == libs[i])
    p1 <- mk_panel(filter(d, metric == "demand"), ylab = "Production (million tonnes)",
                   xlab = if (last) "Year" else NULL, ylim = ylim_dem, show_xticks = last)
    p2 <- mk_panel(filter(d, metric == "fraction_trade"), ylab = "Fraction traded (%)",
                   xlab = if (last) "Year" else NULL, ylim = ylim_frac, show_xticks = last,
                   show_color_legend = show_legend && i == 1, show_shape_legend = show_legend && last)
    rows <- c(rows, list(row_strip(paste("Trade Constraints:", lib_short[[libs[i]]])), p1 | p2))
  }
  wrap_plots(rows, ncol = 1, heights = c(0.12, rep(c(0.08, 1), length(libs))))
}

blocks <- purrr::map2(fg_order, seq_along(fg_order), ~ build_group_block(.x, show_legend = .y == 1))

# two blocks per row with a centre gutter
add_center_gutter <- function(left_block, right_block, gap = 0.06) {
  (left_block | plot_spacer() | right_block) + plot_layout(widths = c(1, gap, 1))
}
row1 <- add_center_gutter(blocks[[1]], blocks[[2]])
row2 <- add_center_gutter(blocks[[3]], blocks[[4]])
row3 <- add_center_gutter(blocks[[5]], blocks[[6]])
row_gap <- 0.02

final <- row1 / plot_spacer() / row2 / plot_spacer() / row3 +
  plot_layout(heights = c(1, row_gap, 1, row_gap, 1), guides = "collect") &
  theme(
    legend.position   = "right",
    legend.title      = element_text(size = 13, face = "bold"),
    legend.text       = element_text(size = 13),
    legend.key.width  = unit(30, "pt"),
    legend.key.height = unit(25, "pt"),
    legend.spacing.y  = unit(30, "pt")
  ) &
  guides(
    color = guide_legend(title = "Diet", keyheight = unit(20, "pt"), byrow = TRUE, override.aes = list(size = 3.5)),
    shape = guide_legend(title = "RCP",  keyheight = unit(20, "pt"), byrow = TRUE, override.aes = list(size = 3.5))
  )

print(final)
ggsave("fig_data/global_agg.png", final, width = 14, height = 6 + 6 * length(GLOBAL_LIBS), dpi = 300)


###-----------------------------------------------------------###
### PERCENTAGE CHANGE ###
###-----------------------------------------------------------###

df <- read_csv("fig_data/perc_change.csv", show_col_types = FALSE) %>%
  filter(diet_scn %in% diet_levels)

# central scenario (RCP 2.6, medium constraints); bars show the 2050 range across the six climate x trade combinations
is_central <- function(lib, rcp) lib == "med" & near(rcp, 2.6)

df_summary <- df %>%
  filter(year %in% c(2030, 2050)) %>%
  group_by(year, diet_scn, food_group) %>%
  summarise(supply_lo = min(supply_growth) * 100, supply_hi = max(supply_growth) * 100,
            trade_lo  = min(trade_growth) * 100,  trade_hi  = max(trade_growth) * 100,
            supply_growth = supply_growth[is_central(lib_scn, RCP)] * 100,
            trade_growth  = trade_growth[is_central(lib_scn, RCP)] * 100,
            .groups = "drop") %>%
  mutate(diet_scn   = factor(diet_scn, levels = rev(diet_levels)),
         food_group = factor(food_group, levels = fg_order))

dumbbell <- function(prefix, title, show_y = TRUE, legend = "none") {
  stem <- sub("_growth", "", prefix)                       # "supply" or "trade"
  d <- df_summary %>% filter(year == 2050) %>%
    mutate(x = .data[[prefix]], lo = .data[[paste0(stem, "_lo")]], hi = .data[[paste0(stem, "_hi")]])
  ggplot(d, aes(y = diet_scn, colour = diet_scn)) +
    geom_vline(xintercept = 0, colour = "grey70", linewidth = 0.3) +
    geom_segment(aes(x = 0, xend = x, yend = diet_scn), linewidth = 0.8, alpha = 0.2) +
    geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.25, linewidth = 0.5) +
    geom_point(aes(x = x), size = 2.5) +
    facet_wrap(~ food_group, scales = "free_x", ncol = 1) +
    scale_color_manual(values = diet_cols, breaks = diet_levels, name = "Diet") +
    labs(x = NULL, y = NULL, title = title) +
    theme_minimal(base_size = 10) +
    theme(panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
          strip.text = element_text(face = "bold", size = 9),
          axis.text.y = if (show_y) element_text() else element_blank(),
          legend.position = "none", panel.spacing.y = unit(1.2, "lines"))
}

p_final <- (dumbbell("supply_growth", "Production growth, 2020 to 2050 (%)") + theme(plot.margin = margin(5, 15, 5, 5)) +
              plot_spacer() +
              dumbbell("trade_growth", "Trade growth, 2020 to 2050 (%)", show_y = FALSE, legend = "bottom") +
              theme(plot.margin = margin(5, 5, 5, 15))) +
  plot_layout(widths = c(1, 0.08, 1), guides = "collect") &
  theme(legend.position = "none")

print(p_final)
ggsave("fig_data/production_trade_growth.png", p_final, width = 8, height = 10, dpi = 300)


###-----------------------------------------------------------###
### 2020 BASELINE SUPPLY, IMPORT AND EXPORT VOLUMES AND SHARES ###
###-----------------------------------------------------------###

df <- read_csv("fig_data/country_fractions.csv", show_col_types = FALSE) %>%
  filter(diet_scn %in% diet_levels) %>%
  mutate(diet_scn = factor(diet_scn, levels = diet_levels))

# 2020 baseline (average across the repeated scenarios)
bl <- df %>%
  filter(year == 2020) %>%
  group_by(region_group_IMPACT, food_group) %>%
  summarise(vol_sup = mean(supply) / 1e3, vol_imp = mean(`import`) / 1e3, vol_exp = mean(export) / 1e3,   # kt to Mt
            sh_sup = mean(perc_sup), sh_imp = mean(perc_imp), sh_exp = mean(perc_exp), .groups = "drop") %>%
  mutate(region_group_IMPACT = factor(region_group_IMPACT, levels = rev(region_order)),
         food_group = factor(food_group, levels = fg_order))

vol_max <- max(bl$vol_sup, bl$vol_imp, bl$vol_exp)
sh_max  <- max(bl$sh_sup, bl$sh_imp, bl$sh_exp)

make_heatmap <- function(data, value_col, title, fmt = "%.0f", palette = "seq", lim_max = NULL, show_y = TRUE) {
  vals <- data[[value_col]]
  lims <- c(0, ifelse(is.null(lim_max), max(vals), lim_max))
  fill_scale <- scale_fill_distiller(palette = if (palette == "seq") "YlOrRd" else "Blues",
                                     direction = 1, limits = lims, name = NULL)
  p <- data %>%
    ggplot(aes(y = region_group_IMPACT, x = food_group, fill = .data[[value_col]])) +
    geom_tile(colour = "white", linewidth = 0.6) +
    geom_text(aes(label = sprintf(fmt, .data[[value_col]]),
                  colour = ifelse(.data[[value_col]] > 0.6 * lims[2], "high", "low")),
              size = 3, show.legend = FALSE) +
    scale_colour_manual(values = c("high" = "white", "low" = "grey25")) +
    fill_scale +
    scale_x_discrete(labels = function(x) str_wrap(x, width = 15)) +
    labs(title = title, x = NULL, y = NULL) +
    theme_minimal(base_size = 10) +
    theme(axis.text.x = element_text(size = 9, angle = 45, hjust = 1), axis.text.y = element_text(size = 9),
          panel.grid = element_blank(), legend.position = "bottom",
          legend.key.height = unit(0.25, "cm"), legend.key.width = unit(1.8, "cm"),
          legend.margin = margin(t = -5, b = 0), plot.title = element_text(face = "bold", size = 11))
  if (!show_y) p <- p + theme(axis.text.y = element_blank())
  p
}

v_sup <- make_heatmap(bl, "vol_sup", "Supply",  fmt = "%.0f", palette = "seq",   lim_max = vol_max, show_y = TRUE)
v_imp <- make_heatmap(bl, "vol_imp", "Imports", fmt = "%.0f", palette = "seq",   lim_max = vol_max, show_y = FALSE)
v_exp <- make_heatmap(bl, "vol_exp", "Exports", fmt = "%.0f", palette = "seq",   lim_max = vol_max, show_y = FALSE)
s_sup <- make_heatmap(bl, "sh_sup",  "Supply",  fmt = "%.1f", palette = "blues", lim_max = sh_max,  show_y = TRUE)
s_imp <- make_heatmap(bl, "sh_imp",  "Imports", fmt = "%.1f", palette = "blues", lim_max = sh_max,  show_y = FALSE)
s_exp <- make_heatmap(bl, "sh_exp",  "Exports", fmt = "%.1f", palette = "blues", lim_max = sh_max,  show_y = FALSE)

vol_label <- wrap_elements(textGrob("Volume (Mt)", gp = gpar(fontsize = 12, fontface = "bold")))
sh_label  <- wrap_elements(textGrob("Share of global total (%)", gp = gpar(fontsize = 12, fontface = "bold")))

top_row    <- (v_sup | v_imp | v_exp) + plot_layout(guides = "collect") & theme(legend.position = "bottom")
bottom_row <- (s_sup | s_imp | s_exp) + plot_layout(guides = "collect") & theme(legend.position = "bottom")

fig <- (vol_label / top_row / sh_label / bottom_row) +
  plot_layout(heights = c(0.08, 1, 0.2, 1)) &
  theme(plot.margin = margin(4, 6, 4, 6))

print(fig)
ggsave("fig_data/baseline_2020_shares.png", fig, width = 10, height = 9, dpi = 300)


###-----------------------------------------------------------###
### HEATMAPS OF CHANGING SUPPLY, IMPORT AND EXPORT SHARES ###
###-----------------------------------------------------------###

df_mid <- df %>%
  filter(lib_scn == "med", near(RCP, 2.6)) %>%
  group_by(region_group_IMPACT, year, diet_scn, food_group) %>%
  summarise(sup = mean(perc_sup), imp = mean(perc_imp), exp = mean(perc_exp), .groups = "drop")

baseline <- df_mid %>%
  filter(year == 2020, diet_scn == "BMK") %>%
  select(region_group_IMPACT, food_group, sup_2020 = sup, imp_2020 = imp, exp_2020 = exp)

change <- df_mid %>%
  filter(year == 2050) %>%
  select(region_group_IMPACT, diet_scn, food_group, sup_2050 = sup, imp_2050 = imp, exp_2050 = exp) %>%
  left_join(baseline, by = c("region_group_IMPACT", "food_group")) %>%
  mutate(sup_change = sup_2050 - sup_2020,
         imp_change = imp_2050 - imp_2020,
         exp_change = exp_2050 - exp_2020,
         region_group_IMPACT = factor(region_group_IMPACT, levels = rev(region_order)),
         food_group = factor(food_group, levels = fg_order))

vlim_global <- max(abs(change$sup_change), abs(change$imp_change), abs(change$exp_change), na.rm = TRUE)

make_change_heatmap <- function(data, value_col, title) {
  data %>%
    ggplot(aes(y = region_group_IMPACT, x = food_group, fill = .data[[value_col]])) +
    geom_tile(colour = "white", linewidth = 0.6) +
    geom_text(aes(label = sprintf("%+.1f", .data[[value_col]]),
                  fontface = ifelse(abs(.data[[value_col]]) > 10, "bold", "plain"),
                  colour = ifelse(abs(.data[[value_col]]) > vlim_global * 0.55, "high", "low")),
              size = 3, show.legend = FALSE) +
    scale_colour_manual(values = c("high" = "white", "low" = "grey25")) +
    facet_wrap(~ diet_scn, ncol = 1) +
    scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B", midpoint = 0,
                         limits = c(-vlim_global, vlim_global), name = NULL) +
    scale_x_discrete(labels = function(x) str_wrap(x, width = 15)) +
    labs(title = title, x = NULL, y = NULL) +
    theme_minimal(base_size = 10) +
    theme(axis.text.x = element_text(size = 9, angle = 45, hjust = 1), axis.text.y = element_text(size = 9),
          strip.text = element_text(size = 10.5), panel.grid = element_blank(), legend.position = "bottom",
          legend.key.height = unit(0.25, "cm"), legend.key.width = unit(2.5, "cm"),
          legend.margin = margin(t = -5, b = 0), plot.title = element_text(face = "bold", size = 11))
}

fig_sup <- make_change_heatmap(change, "sup_change", "Supply")
fig_imp <- make_change_heatmap(change, "imp_change", "Imports") + theme(axis.text.y = element_blank())
fig_exp <- make_change_heatmap(change, "exp_change", "Exports") + theme(axis.text.y = element_blank())

bottom_label <- wrap_elements(textGrob("Change in regional shares, 2020 to 2050 (percentage points)", gp = gpar(fontsize = 10.5)))

fig_all <- ((fig_sup | fig_imp | fig_exp) / bottom_label) +
  plot_layout(heights = c(1, 0.04), guides = "collect") &
  theme(plot.margin = margin(5, 8, 5, 8), legend.position = "bottom")

print(fig_all)
ggsave("fig_data/changing_shares.png", fig_all, width = 10, height = 14, dpi = 300)

###-----------------------------------------------------------###
### CHANGING SHARES FOR MAIN - SUMMARIZED ###
###-----------------------------------------------------------###

alt_label <- "Alternative diets (mean)"

df <- read_csv("fig_data/country_fractions.csv", show_col_types = FALSE) %>%
  filter(diet_scn %in% diet_levels, lib_scn == "med", near(as.numeric(RCP), 2.6))

base20 <- df %>%
  filter(year == 2020, diet_scn == "BMK") %>%
  group_by(region_group_IMPACT, food_group) %>%
  summarise(imp_2020 = mean(perc_imp), exp_2020 = mean(perc_exp), .groups = "drop")

change_main <- df %>%
  filter(year == 2050) %>%
  mutate(diet_grp = factor(if_else(diet_scn == "BMK", "BMK", alt_label), levels = c("BMK", alt_label))) %>%
  group_by(region_group_IMPACT, diet_grp, food_group) %>%
  summarise(imp_2050 = mean(perc_imp), exp_2050 = mean(perc_exp), .groups = "drop") %>%
  left_join(base20, by = c("region_group_IMPACT", "food_group")) %>%
  mutate(imp_change = imp_2050 - imp_2020,
         exp_change = exp_2050 - exp_2020,
         region_group_IMPACT = factor(region_group_IMPACT, levels = rev(region_order)),
         food_group = factor(food_group, levels = fg_order))

vlim_main <- max(abs(c(change_main$imp_change, change_main$exp_change)), na.rm = TRUE)

heat_main <- function(data, value_col, title, show_y = TRUE) {
  ggplot(data, aes(y = region_group_IMPACT, x = food_group, fill = .data[[value_col]])) +
    geom_tile(colour = "white", linewidth = 0.6) +
    geom_text(aes(label = sprintf("%+.1f", .data[[value_col]]),
                  fontface = ifelse(abs(.data[[value_col]]) > 10, "bold", "plain"),
                  colour = ifelse(abs(.data[[value_col]]) > vlim_main * 0.55, "high", "low")),
              size = 3, show.legend = FALSE) +
    scale_colour_manual(values = c(high = "white", low = "grey25")) +
    facet_wrap(~ diet_grp, ncol = 1) +
    scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B", midpoint = 0,
                         limits = c(-vlim_main, vlim_main), name = NULL) +
    scale_x_discrete(labels = function(x) str_wrap(x, width = 15)) +
    labs(title = title, x = NULL, y = NULL) +
    theme_minimal(base_size = 10) +
    theme(axis.text.x = element_text(size = 9, angle = 45, hjust = 1),
          axis.text.y = if (show_y) element_text(size = 9) else element_blank(),
          strip.text = element_text(size = 10), panel.grid = element_blank(),
          plot.title = element_text(face = "bold", size = 11))
}

fig <- ((heat_main(change_main, "imp_change", "Imports") |
           heat_main(change_main, "exp_change", "Exports", show_y = FALSE)) /
          wrap_elements(textGrob("Change in share of global total, 2020 to 2050 (percentage points)",
                                  gp = gpar(fontsize = 10)))) +
  plot_layout(heights = c(1, 0.05), guides = "collect") &
  theme(legend.position = "bottom", legend.key.height = unit(0.25, "cm"),
        legend.key.width = unit(2.5, "cm"), plot.margin = margin(5, 8, 5, 8))

print(fig)
ggsave("fig_data/changing_shares_main.png", fig, width = 9, height = 7, dpi = 300)


###-----------------------------------------------------------###
### DECOMPOSITION ###
###-----------------------------------------------------------###

reg_df <- read_csv("fig_data/decompose.csv", show_col_types = FALSE)

plot_crop_variance_stacks <- function(reg_df, crop_code = "Grains", vari = "supply", years = 2050) {
  d <- reg_df %>%
    mutate(mean_k = mean / 1e3, var_M = var / 1e6,
           region = fct_rev(factor(region_group_IMPACT))) %>%
    filter(food_group == crop_code, year %in% years, y == vari) %>%
    pivot_longer(c(diet_share, lib_share, RCP_share), names_to = "lever", values_to = "share") %>%
    mutate(lever = factor(recode(lever, diet_share = "Diet", lib_share = "Trade", RCP_share = "Climate"),
                          levels = c("Diet", "Trade", "Climate")),
           var_comp_M = share * var_M)
  
  lab_df <- d %>% distinct(year, food_group, region, var_M, mean_k)
  
  ggplot(d, aes(x = var_comp_M, y = region, fill = lever)) +
    geom_col(width = 0.8) +
    geom_text(data = lab_df, aes(x = var_M, y = region, label = paste0(" ", number(mean_k, accuracy = 1, big.mark = ","))),
              inherit.aes = FALSE, hjust = 0, size = 4) +
    (if (length(years) > 1) facet_wrap(~ year, ncol = 1, scales = "free") else NULL) +
    scale_x_continuous(labels = label_number(big.mark = ","), expand = expansion(mult = c(0, 0.25))) +
    scale_fill_manual(values = c("Diet" = "#0072B2", "Trade" = "#009E73", "Climate" = "#E69F00"), name = NULL) +
    labs(subtitle = crop_code, x = "Variance across scenarios (Mt²)", y = NULL) +
    theme_minimal(base_size = 14) +
    theme(legend.position = "bottom", panel.grid.major.y = element_blank())
}

variance_grid <- function(vari, years = 2050, ncol = 3, gap = 15) {
  plots <- lapply(fg_order, \(g) plot_crop_variance_stacks(reg_df, crop_code = g, vari = vari, years = years) +
                    theme(plot.margin = margin(gap, gap, gap, gap)))
  n <- length(plots)
  row_indices <- split(seq_len(n), ceiling(seq_len(n) / ncol))
  last_row <- row_indices[[length(row_indices)]]
  keep_xtitle <- last_row[ceiling(length(last_row) / 2)]
  leftmost <- vapply(row_indices, function(v) v[1], integer(1))
  plots <- lapply(seq_along(plots), function(i) {
    p <- plots[[i]] + theme(axis.title.x = if (i == keep_xtitle) element_text() else element_blank())
    if (!(i %in% leftmost)) p <- p + theme(axis.title.y = element_blank(), axis.text.y = element_blank(),
                                           axis.ticks.y = element_blank())
    p
  })
  wrap_plots(plots, ncol = ncol, guides = "collect") & theme(legend.position = "bottom")
}

reg_df <- read_csv("fig_data/decompose.csv", show_col_types = FALSE)

p_sup <- variance_grid("supply") & theme(legend.position = "none")
p_exp <- variance_grid("export")
p <- wrap_elements(full = p_sup) / wrap_elements(full = p_exp) +
  plot_annotation(tag_levels = "a") & theme(plot.tag = element_text(face = "bold", size = 18))
ggsave("fig_data/decompose.png", p, width = 12, height = 14, dpi = 300)

###-----------------------------------------------------------###
### RESILIENCE: IMPORT DEPENDENCE AND SUPPLIER CONCENTRATION ###
###-----------------------------------------------------------###

metric_labs <- c(import_dep = "Import dependence (% of demand)", hhi = "Supplier concentration (HHI)")

wrap_lab <- function(x, width = 14)
  vapply(x, function(s) paste(strwrap(s, width), collapse = "\n"), character(1), USE.NAMES = FALSE)

# Dots = central scenario (rcp_dot, medium constraints)
# Lines = range across all trade scenarios and all RCPs in `rcp`
# Dashed tick = 2020 baseline
# by_region = FALSE: both measures side by side (main figure)
# by_region = TRUE:  one measure (metric_keep), one panel per region (needs region_group_IMPACT)
plot_import_dep <- function(df, rcp = c(2.6, 7), rcp_dot = 2.6, by_region = FALSE, crops = fg_order,
                            regions = if (exists("region_order")) region_order else NULL,
                            metric_keep = names(metric_labs), ncol_reg = 4, pt_size = 2.3) {
  if (by_region && length(metric_keep) != 1) stop("by_region = TRUE plots one metric at a time")
  keys     <- c("food_group", if (by_region) "region")
  scale100 <- if (max(df$import_dep, na.rm = TRUE) <= 1.5) 100 else 1
  
  d <- df %>%
    mutate(across(c(diet_scn, lib_scn, RCP, scen), as.character),
           RCPn       = suppressWarnings(as.numeric(RCP)),
           is2020     = scen == "2020" | diet_scn == "2020",
           import_dep = scale100 * import_dep) %>%
    filter(food_group %in% crops)
  if (by_region) {
    lv <- if (is.null(regions)) sort(unique(d$region_group_IMPACT)) else regions
    d  <- d %>% mutate(region = factor(region_group_IMPACT, levels = lv))
  }
  
  hh <- d %>%
    select(all_of(keys), diet_scn, RCPn, lib_scn, is2020, import_dep, hhi) %>%
    pivot_longer(c(import_dep, hhi), names_to = "metric", values_to = "value", values_drop_na = TRUE) %>%
    filter(metric %in% metric_keep) %>%
    mutate(metric = factor(metric, levels = names(metric_labs), labels = unname(metric_labs)),
           fg_y = match(food_group, rev(crops)))
  
  base20 <- hh %>% filter(is2020) %>% distinct(across(all_of(keys)), metric, .keep_all = TRUE)
  fut <- hh %>%
    filter(!is2020, diet_scn %in% diet_levels, round(RCPn, 1) %in% round(rcp, 1)) %>%
    mutate(diet_scn = factor(diet_scn, levels = diet_levels),
           y = fg_y - (as.integer(diet_scn) - 3) * 0.15)            # BMK on top within each row
  pts <- fut %>% filter(lib_scn == "med", near(RCPn, rcp_dot))      # central scenario
  rng <- fut %>% group_by(across(all_of(keys)), diet_scn, metric, y) %>%
    summarise(lo = min(value), hi = max(value), .groups = "drop")    # across trade and climate
  
  bands <- tibble(ymin = seq(1, length(crops), by = 2) - 0.5,
                  ymax = seq(1, length(crops), by = 2) + 0.5)        # shade every other row
  
  facets <- if (by_region) {
    facet_wrap(~ region, ncol = ncol_reg)                            # same x-axis for all regions
  } else {
    facet_wrap(~ metric, scales = "free_x")
  }
  
  lab_rng <- if (length(rcp) > 1) "Scenario range\n(climate × trade)" else "Scenario range\n(trade)"
  
  ggplot() +
    geom_rect(data = bands, aes(xmin = -Inf, xmax = Inf, ymin = ymin, ymax = ymax),
              fill = "grey50", alpha = 0.07, colour = NA) +
    geom_segment(data = base20, aes(x = value, xend = value, y = fg_y - 0.42, yend = fg_y + 0.42,
                                    linetype = "2020 baseline"),
                 colour = "grey25", linewidth = 0.7, key_glyph = "vpath") +
    geom_segment(data = rng, aes(x = lo, xend = hi, y = y, yend = y, colour = diet_scn, alpha = lab_rng),
                 linewidth = 0.7) +
    geom_point(data = pts, aes(x = value, y = y, colour = diet_scn), size = pt_size) +
    facets +
    scale_y_continuous(breaks = seq_along(crops), labels = wrap_lab(rev(crops)),
                       expand = expansion(add = 0.1)) +
    scale_colour_manual(values = diet_cols, breaks = diet_levels, name = "Diet scenario") +
    scale_alpha_manual(values = 1, name = NULL) +
    scale_linetype_manual(values = "63", name = NULL) +
    guides(colour   = guide_legend(order = 1),
           alpha    = guide_legend(order = 2, override.aes = list(colour = "grey35", linewidth = 0.9)),
           linetype = guide_legend(order = 3)) +
    labs(x = if (by_region) unname(metric_labs[metric_keep]) else NULL, y = NULL) +
    theme_minimal(base_size = 12) +
    theme(panel.grid.minor = element_blank(), panel.grid.major.y = element_blank(),
          panel.spacing.x = unit(if (by_region) 1 else 2, "lines"), panel.spacing.y = unit(1, "lines"),
          panel.border = element_rect(colour = "grey85", fill = NA),
          strip.text = element_text(face = "bold", size = 13),
          axis.text.y = element_text(lineheight = 0.9),
          legend.position = "right",
          legend.key.height = unit(1.6, "lines"),
          legend.spacing.y = unit(0.8, "lines"))
}

# Main figure
agg_df <- read_csv("fig_data/hhi_sum.csv", show_col_types = FALSE)

p_main <- plot_import_dep(agg_df)
print(p_main)
ggsave("fig_data/import_dependence_hhi.png", p_main, width = 10, height = 6, dpi = 300)

# Supplementary figures, by region: one per measure
agg_df_reg <- read_csv("fig_data/hhi_sum_reg.csv", show_col_types = FALSE)

for (m in c("import_dep", "hhi")) {
  p_reg <- plot_import_dep(agg_df_reg, by_region = TRUE, metric_keep = m, pt_size = 1.6)
  print(p_reg)
  ggsave(sprintf("fig_data/%s_reg.png", m), p_reg, width = 13, height = 9, dpi = 300)
}

###-----------------------------------------------------------###
### PARTIAL ADOPTION (50% DIETS) ###
###-----------------------------------------------------------###

d50 <- read_csv("fig_data/diet50.csv", show_col_types = FALSE) %>%
  mutate(family     = factor(family, levels = rev(c("FLX", "PSC", "VEG", "VGN"))),
         adoption   = factor(adoption, levels = c(0, 50, 100), labels = c("0% (BMK)", "50%", "100%")),
         food_group = factor(food_group, levels = fg_order))

diet50_col <- function(var, title, show_y = TRUE) {
  ggplot(d50, aes(.data[[var]], family, colour = family)) +
    geom_vline(xintercept = 0, colour = "grey70", linewidth = 0.3) +
    geom_line(aes(group = family), linewidth = 0.8, alpha = 0.35) +
    geom_point(aes(shape = adoption), size = 2.5, stroke = 1, fill = "white") +
    facet_wrap(~ food_group, scales = "free_x", ncol = 1) +
    scale_colour_manual(values = diet_cols, guide = "none") +
    scale_shape_manual(values = c(4, 21, 19), name = "Adoption of the alternative diet") +
    labs(x = NULL, y = NULL, title = title) +
    theme_minimal(base_size = 10) +
    theme(panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
          strip.text = element_text(face = "bold", size = 9),
          axis.text.y = if (show_y) element_text() else element_blank(),
          panel.spacing.y = unit(1.2, "lines"))
}

p50 <- (diet50_col("supply_growth", "Production growth, 2020 to 2050 (%)") + theme(plot.margin = margin(5, 15, 5, 5)) +
          plot_spacer() +
          diet50_col("trade_growth", "Trade growth, 2020 to 2050 (%)", show_y = FALSE) +
          theme(plot.margin = margin(5, 5, 5, 15))) +
  plot_layout(widths = c(1, 0.08, 1), guides = "collect") &
  theme(legend.position = "bottom") &
  guides(shape = guide_legend(title.position = "top", title.hjust = 0.5))

print(p50)
ggsave("fig_data/diet50.png", p50, width = 8, height = 10, dpi = 300)


###-----------------------------------------------------------###
### LAND: HARVESTED-AREA CHANGE 2020 TO 2050 ###
###-----------------------------------------------------------###

LAND_RCP <- "2.6"

lr <- read_csv("fig_data/land_region.csv", show_col_types = FALSE) %>%
  filter(as.character(RCP) == LAND_RCP, diet_scn %in% diet_levels) %>%
  mutate(diet_scn = factor(diet_scn, levels = rev(diet_levels)),
         region = factor(region_group_IMPACT, levels = rev(region_order)),
         lib_scn = factor(lib_scn, levels = lib_levels, labels = paste(lib_labels[lib_levels], "trade")))

p_reg <- ggplot(lr, aes(change_Mha, region, fill = diet_scn)) +
  geom_vline(xintercept = 0, colour = "grey50") +
  geom_col(position = position_dodge(width = 0.8), width = 0.75) +
  facet_wrap(~ lib_scn, nrow = 1) +
  scale_fill_manual(values = diet_cols, breaks = diet_levels, name = "Diet") +
  labs(x = "Change in harvested area, 2020 to 2050 (Mha)", y = NULL) +
  theme_minimal(base_size = 12) +
  theme(panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
        panel.spacing.x = unit(2, "lines"),                          
        panel.border = element_rect(colour = "grey85", fill = NA),   
        strip.text = element_text(face = "bold", size = 13), legend.position = "bottom")

print(p_reg)
ggsave("fig_data/land_region.png", p_reg, width = 12, height = 6, dpi = 300)

key_groups <- c(IND = "Expands mainly for domestic demand", NGA = "Expands mainly for domestic demand",
                ETH = "Expands mainly for domestic demand",
                TZA = "Expands mainly for export", CIV = "Expands mainly for export",
                MMR = "Expands mainly for export",
                CHM = "Contracts", UKR = "Contracts", USA = "Contracts")
KEY_COUNTRIES <- names(key_groups)
short_names   <- c("United Republic of Tanzania" = "Tanzania", "United States of America" = "United States")

lc <- read_csv("fig_data/land_country.csv", show_col_types = FALSE) %>%
  filter(as.character(RCP) == LAND_RCP, abbreviation %in% KEY_COUNTRIES, diet_scn %in% diet_levels) %>%
  mutate(name     = recode(`Region or country`, !!!short_names),
         country  = factor(name, levels = unique(name[match(KEY_COUNTRIES, abbreviation)])),
         group    = factor(key_groups[abbreviation], levels = unique(key_groups)),
         diet_scn = factor(diet_scn, levels = rev(diet_levels)),
         lib_scn  = factor(lib_scn, levels = lib_levels))

xlim_ctry <- range(c(0, lc$perc_area_diff))           # same x-axis in every row

row_plot <- function(g, last = FALSE) {
  ggplot(filter(lc, group == g), aes(perc_area_diff, diet_scn, colour = lib_scn)) +
    geom_vline(xintercept = 0, colour = "grey50") +
    geom_line(aes(group = diet_scn), colour = "grey80", linewidth = 0.8) +
    geom_point(size = 3) +
    facet_wrap(~ country, nrow = 1) +
    scale_x_continuous(limits = xlim_ctry) +
    scale_colour_manual(values = lib_cols, breaks = lib_levels, labels = lib_short, name = "Trade constraints") +
    labs(title = g, x = if (last) "Change in harvested area, 2020 to 2050 (%)" else NULL, y = NULL) +
    theme_minimal(base_size = 12) +
    theme(panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
          panel.spacing.x = unit(2, "lines"),
          panel.border = element_rect(colour = "grey85", fill = NA),
          strip.text = element_text(face = "bold"),
          plot.title = element_text(face = "bold", size = 12, colour = "grey30"))
}

grps   <- levels(lc$group)
p_ctry <- wrap_plots(lapply(seq_along(grps), \(i) row_plot(grps[i], last = i == length(grps))),
                     ncol = 1, guides = "collect") &
  theme(legend.position = "bottom")

print(p_ctry)
ggsave("fig_data/land_key_countries.png", p_ctry, width = 10, height = 8, dpi = 300)