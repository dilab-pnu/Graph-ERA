"""Data declarations only. Not imported by the controller."""
import json

def dictionary():
    performance = dict(kind="number", unit_field="unit", metric_field="metric",
                       qualifier_field="qualifier", conditions=["condition"])
    thickness = dict(kind="number", inline=True, metric="thickness")
    fields = {
        "Circuit_Performance": {"value": performance},
        "Transistor_Performance": {"value": performance},
        "Interlayer_Dielectric": {"thickness": thickness},
        "Transistor_Layer": {"thickness": thickness},
        "M3D_Device_Stack": {"thermal_budget": dict(kind="number", inline=True)},
        "Paper": {"year": dict(kind="number")},
        "Element": {"atomic_number": dict(kind="number")},
        "Transistor": {"tier_order": dict(kind="number")},
    }
    fields["Process_Event"] = {"temperature": dict(kind="number", inline=True,
        singleton=True, thousands=",", metric="temperature")}
    units = {}
    for dimension, symbol in (("time","s"), ("length","m"), ("voltage","V"),
                              ("power","W"), ("current","A"), ("energy","J"),
                              ("frequency","Hz")):
        for prefix, exponent in (("",0), ("m",-3), ("u",-6), ("\u00b5",-6),
                                 ("\u03bc",-6), ("n",-9), ("p",-12), ("f",-15),
                                 ("k",3), ("M",6), ("G",9)):
            units[prefix + symbol] = dict(dimension=dimension, scale=f"1e{exponent}")
    units["\u00b0C"] = dict(dimension="temperature", scale=1, offset="273.15")
    units["K"] = dict(dimension="temperature", scale=1)
    units["\u00c5"] = dict(dimension="length", scale="1e-10")
    return dict(fields=fields, units=units, unit_aliases={
        "degrees Celsius": "\u00b0C", "degree Celsius": "\u00b0C"})


if __name__ == "__main__":
    print(json.dumps(dictionary(), indent=2))
