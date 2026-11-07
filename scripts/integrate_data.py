#here we combine three raw tables into one singular table , 
#this script only adds a new table to the database, it does not modify any of the existing tables

import sqlite3
from pathlib import Path

#this is the path to the database file
DB = Path(__file__).resolve().parent.parent / "db" / "cars.sqlite"

USD_TO_CAD = 1.41    #this is the conversion rate from USD to CAD, we will use this to convert all USD prices to CAD prices
                     #this rate is from Nov. 7, 2026 - VIA "Google Finance" (https://www.google.com/finance/quote/USD-CAD?sa=X&sqi=2&ved=2ahUKEwi5jrmZuPaXAxUIk4kEHV_UNgoQmY0JegQIFBAw) 
                
SQL = f"""
DROP TABLE IF EXISTS combined_cars;

CREATE TABLE combined_cars AS
SELECT 'autotrader_toronto' AS source, rowid AS source_row, 'CAD' AS currency, Lower(TRIM(Make)) AS make, Lower(TRIM(Model)) AS model,
        CAST(Year AS INTEGER) AS year, CAST(REPLACE(REPLACE(Kilometres, ' km', ''), ',', '') AS REAL) AS mileage_km,
        CAST(Price AS REAL) AS price, CAST(Price AS REAL) AS price_cad
FROM autotrader_ontario_originaldata

UNION ALL

SELECT 'carscom', rowid, 'USD', LOWER(TRIM(brand)), LOWER(TRIM(model)), CAST(model_year AS INTEGER),
        CAST(REPLACE(REPLACE(milage, ' mi.', ''), ',', '') AS REAL) * 1.60934,
        CAST(REPLACE(REPLACE(price, '$', ''), ',', '') AS REAL), CAST(REPLACE(REPLACE(price, '$', ''), ',', '') AS REAL) * {USD_TO_CAD}
FROM carscom_usa_used_cars

UNION ALL

SELECT 'craigslist', rowid, 'USD', LOWER(TRIM(manufacturer)), LOWER(TRIM(model)), CAST(year AS INTEGER),
        CAST(odometer AS REAL) * 1.60934,
        CAST(price AS REAL), CAST(price AS REAL) * {USD_TO_CAD}
FROM craigslist_usa_vehicles;
"""

con = sqlite3.connect(DB)
con.executescript(SQL)
con.commit()

con.close()


