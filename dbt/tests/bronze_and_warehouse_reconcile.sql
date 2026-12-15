-- every loan landed in bronze reaches the loan book, month by month, and nothing extra appears
with b as (
    select issue_month, count(*) as n
    from read_parquet('{{ bronze_glob() }}', hive_partitioning = true) group by 1
), f as (
    select issue_month, count(*) as n from {{ ref('fct_loans') }} group by 1
)
select coalesce(b.issue_month, f.issue_month) as issue_month, b.n as bronze_rows, f.n as warehouse_rows
from b full join f using (issue_month)
where b.n is distinct from f.n
