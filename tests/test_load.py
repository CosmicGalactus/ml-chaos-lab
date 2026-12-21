import pandas as pd

from chaoslab.data.load import load_raw

HEADER = (",trans_date_trans_time,cc_num,merchant,category,amt,first,last,gender,street,city,state,"
          "zip,lat,long,city_pop,job,dob,trans_num,unix_time,merch_lat,merch_long,is_fraud\n")


def row(ts, num):
    return (f'0,{ts},4000000000000000001,"fraud_Rao, Sons",travel,9.5,Asha,Rao,F,1 Rd,Pune,MH,411001,'
            f"18.5,73.8,900,Nurse,1988-03-09,{num},1325376018,18.6,73.9,0\n")


def test_files_are_joined_sorted_and_renamed_without_personal_columns(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text(HEADER + row("2020-02-01 00:00:00", "later"))
    b.write_text(HEADER + row("2019-01-01 00:00:18", "earlier"))
    df = load_raw([a, b])
    assert df["txn_id"].tolist() == ["earlier", "later"]
    # The date text is the clock: Sparkov's unix_time column is several years off.
    assert df["ts"].iloc[0] == pd.Timestamp("2019-01-01 00:00:18")
    assert df["card"].iloc[0] == "4000000000000000001"
    assert not {"first", "last", "street", "job"} & set(df.columns)
