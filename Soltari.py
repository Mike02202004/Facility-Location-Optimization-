import json, sys, pathlib
import gurobipy as gp
from gurobipy import GRB


def load_instance(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# Model
def build_and_solve(data):
    # sets
    F, D, R, P = data["facilities"], data["demands"], data["resources"], data["products"]

    # bounds per facility (your JSON uses [lower, upper])
    LB = {f: float(data["prod_bounds"][f][0]) for f in F}
    UB = {f: float(data["prod_bounds"][f][1]) for f in F}

    # params
    req       = data["resource_requirements"]   # req[p][r]
    res_price = data["resource_prices"]         # res_price[f][r]
    ship_cost = data["ship_costs"]              # ship_cost[p]
    price     = data["product_prices"]          # price[d][p]
    dem       = data["product_demand"]          # demand[d][p]
    budget    = float(data["budget"])

    # allowed edges & distances: [{"facility":"A","demand":"2","dist":30}, ...]
    dist    = {(e["facility"], e["demand"]): float(e["dist"]) for e in data["distances"]}
    allowed = {(f, d) for (f, d) in dist.keys()}

    # build model
    m = gp.Model("SoltariPlanning")
    m.Params.OutputFlag = 1

    # decision variables
    y = m.addVars(F, vtype=GRB.BINARY, name="open")   # open/close facility
    q = m.addVars(F, P, lb=0.0, name="produce")       # production
    x = m.addVars(F, D, P, lb=0.0, name="ship")       # shipments (we'll forbid on no-edge)

    # objective: maximize revenue = sum_{f,d,p} price[d,p] * x[f,d,p]
    m.setObjective(
        gp.quicksum(price[d][p] * x[f, d, p] for f in F for d in D for p in P),
        GRB.MAXIMIZE
    )

    # 1) facility lower/upper totals (activated by y)
    m.addConstrs(
        (gp.quicksum(q[f, p] for p in P) >= LB[f] * y[f] for f in F),
        name="LB_total"
    )
    m.addConstrs(
        (gp.quicksum(q[f, p] for p in P) <= UB[f] * y[f] for f in F),
        name="UB_total"
    )

    # 2) production covers outbound shipments (per f,p)
    m.addConstrs(
        (gp.quicksum(x[f, d, p] for d in D) <= q[f, p] for f in F for p in P),
        name="flow"
    )

    # 3) demand caps (per d,p)
    m.addConstrs(
        (gp.quicksum(x[f, d, p] for f in F) <= dem[d][p] for d in D for p in P),
        name="demand_cap"
    )

    # 4) forbid shipments on non-edges
    for f in F:
        for d in D:
            if (f, d) not in allowed:
                m.addConstrs(
                    (x[f, d, p] == 0 for p in P),
                    name=f"forbid_{f}_{d}"
                )

    # 5) global budget: resource + shipping ≤ budget

    # resource cost: sum_f sum_r res_price[f,r] * ( sum_p req[p,r] * q[f,p] )
    resource_cost = gp.quicksum(
        res_price[f][r] * gp.quicksum(req[p][r] * q[f, p] for p in P)
        for f in F for r in R
    )

    # shipping cost: sum_{(f,d) allowed} sum_p dist[f,d] * ship_cost[p] * x[f,d,p]
    shipping_cost = gp.quicksum(
        dist[(f, d)] * ship_cost[p] * x[f, d, p]
        for (f, d) in allowed for p in P
    )

    m.addConstr(resource_cost + shipping_cost <= budget, name="budget")

    # solve
    m.optimize()

    # return objects; also return scalar values for reporting
    rc_val = resource_cost.getValue() if m.Status == GRB.OPTIMAL else None
    sc_val = shipping_cost.getValue() if m.Status == GRB.OPTIMAL else None
    return m, y, q, x, rc_val, sc_val


# Print solution
def print_sol(m, y, q, x, data, res_cost=None, ship_cost=None):
    if m.Status != GRB.OPTIMAL:
        print("No optimal solution. Status:", m.Status)
        return

    F, D, P = data["facilities"], data["demands"], data["products"]

    # theoretical upper bound on revenue (serve all demand at listed prices)
    theo_ub = sum(
        data["product_prices"][d][p] * data["product_demand"][d][p]
        for d in D for p in P
    )

    print("\n----- Objective value -----")
    print(
        f"Total revenue = {m.ObjVal:,.2f}   "
        f"(theoretical maximum total revenue = {theo_ub:,.2f})"
    )

    if res_cost is not None and ship_cost is not None:
        total_cost = res_cost + ship_cost
        print(
            f"Resource cost = {res_cost:,.2f}, "
            f"Shipping cost = {ship_cost:,.2f}, "
            f"Total cost = {total_cost:,.2f}  "
            f"(Budget = {data['budget']:,.2f})"
        )

    print("\n----- Open facilities -----")
    opened = [f for f in F if y[f].X > 0.5]
    print(opened if opened else "None")

    print("\n----- Production plan (units) -----")
    for f in F:
        if y[f].X > 0.5:
            produced = {
                p: round(q[f, p].X, 4)
                for p in P
                if q[f, p].X > 1e-6
            }
            total_here = sum(produced.values())
            print(f"{f}: {produced} | total = {total_here:.4f}")

    print("\n----- Shipments (units) -----")
    for f in F:
        printed_header = False
        for d in D:
            sent = {
                p: round(x[f, d, p].X, 4)
                for p in P
                if x[f, d, p].X > 1e-6
            }
            if sent:
                if not printed_header:
                    print(f"{f}:")
                    printed_header = True
                print(f"  -> {d}: {sent}")
        if printed_header:
            print()


# Main
if __name__ == "__main__":
    default_path = pathlib.Path(__file__).with_name("instance.json")
    inst_path = sys.argv[1] if len(sys.argv) >= 2 else str(default_path)
    print(f"Using data file: {inst_path}")

    data = load_instance(inst_path)
    if not isinstance(data, dict):
        raise RuntimeError(
            "load_instance did not return a dict. Check JSON and loader."
        )

    m, y, q, x, rc, sc = build_and_solve(data)
    # Print solution summary to console
    print_sol(m, y, q, x, data, rc, sc)
