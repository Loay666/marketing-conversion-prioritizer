"""Preprocessing placeholders for the pre-contact modeling table.

Member 02 owns this module. No encoder or scaler is fit here.

TODO: Build a pipeline that learns encodings and scaling on training rows only.
TODO: Drop duration before the pipeline is fit.
TODO: Encode unknown as its own category unless Member 01's written policy says otherwise.
TODO: Avoid scaling pdays while -1 is still a sentinel. Convert that sentinel first.
"""
