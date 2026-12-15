-- cleaning turns bad values into nulls with a flag; it never silently drops or duplicates a loan
select (select count(*) from read_parquet('{{ bronze_glob() }}', hive_partitioning = true)) as bronze,
       (select count(*) from {{ ref('stg_loans') }}) as staged
where bronze <> staged
