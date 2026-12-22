-- Invoked through Shorted's db:prod:psql guard. One consistent, read-only
-- statement. No portal tables, listings, AVMs or anonymous SELECT * exports.
-- The NSW PSI publisher specifies NC-ND, despite the older database tag.
WITH census AS (
  SELECT sal_code, sal_name, state_code, postcode, census_year, population, median_age,
         median_weekly_hhd_income, median_weekly_per_income, median_weekly_rent,
         median_monthly_mortgage, pct_owned_outright, pct_owned_mortgage, pct_rented,
         dwelling_count, pct_born_overseas, pct_english_only, pct_low_personal_income,
         pct_high_personal_income, unemployment_rate, labour_force_participation_rate,
         pct_bachelor_or_higher, pct_separate_house, pct_flat_apartment,
         pct_couple_with_children, pct_lone_person_household,
         seifa_irsad_score, seifa_irsad_decile_aus, seifa_irsad_decile_state,
         seifa_irsd_score, seifa_irsd_decile_aus, seifa_irsd_decile_state,
         seifa_ier_score, seifa_ier_decile_aus, seifa_ier_decile_state,
         seifa_ieo_score, seifa_ieo_decile_aus, seifa_ieo_decile_state,
         source, source_licence, fetched_at
  FROM public.suburb_demographics
  WHERE source IN ('abs_census_2021', 'abs_census_2021_gcp')
    AND source_licence = 'CC-BY-4.0' AND census_year = 2021
), medians AS (
  SELECT r.sal_code, r.state_code, r.region_code, r.region_name, r.postcode,
         p.source, p.source_licence, p.period, p.period_freq, p.value, p.is_preliminary, p.fetched_at
  FROM public.house_prices p JOIN public.house_price_regions r USING(region_code)
  WHERE r.region_type = 'suburb' AND p.measure = 'median_price'
    AND p.dwelling_type = 'house' AND p.unit = 'AUD'
    AND (p.source, p.source_licence, p.period_freq, r.state_code) IN
      (('vg_vic','CC-BY-4.0','A','VIC'), ('vg_sa','CC-BY','Q','SA'))
)
SELECT row_to_json(c)::text FROM census c
UNION ALL SELECT row_to_json(m)::text FROM medians m
UNION ALL

-- Aggregate count only, no asking/sold values, events or property identifiers.
-- A snapshot date is not a sale date or a claim that every listing was seen.
SELECT row_to_json(counts)::text FROM (
  SELECT r.sal_code, SUM(s.for_sale_count)::integer AS observed_listings,
         CURRENT_DATE AS snapshot_date, 'shorted_listing_count' AS source
  FROM public.mv_suburb_listing_stats s JOIN public.house_price_regions r USING(region_code)
  WHERE r.region_type='suburb' AND r.sal_code IS NOT NULL
  GROUP BY r.sal_code HAVING SUM(s.for_sale_count) >= 3
) counts;
