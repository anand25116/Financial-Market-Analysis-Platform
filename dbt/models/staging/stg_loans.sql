-- typed and cleaned loans, one row per loan, straight from the bronze partitions.
-- Nothing is dropped here; suspicious values become null plus a flag, so the counts reconcile with bronze.
select
    id                                                      as loan_id,
    issue_month,
    strptime(issue_d, '%b-%Y')::date                        as issue_date,
    year(strptime(issue_d, '%b-%Y'))                        as issue_year,
    loan_amnt::double                                       as loan_amount,
    revenue                                                 as annual_income,
    -- the source uses 999 for "unknown" debt-to-income, and ~500 later loans have values over 100%,
    -- which can't be a monthly debt-to-income ratio; both become null with a flag
    case when dti_n < 0 or dti_n > 100 then null else dti_n end as dti,
    dti_n < 0 or dti_n > 100                                as dti_unknown,
    fico_n                                                  as fico,
    case
        when emp_length = '< 1 year'  then 0
        when emp_length = '10+ years' then 10
        when regexp_matches(emp_length, '^\d+ years?$') then regexp_extract(emp_length, '^(\d+)', 1)::int
        else null                                           -- 'NI' = not informed
    end                                                     as emp_length_years,
    emp_length                                              as emp_length_raw,
    purpose,
    home_ownership_n                                        as home_ownership,
    addr_state,
    left(zip_code, 3)                                       as zip3,
    "Default"                                               as is_default,
    _source_row,
    _loaded_at
from read_parquet('{{ bronze_glob() }}', hive_partitioning = true)
