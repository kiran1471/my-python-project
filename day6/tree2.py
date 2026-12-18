def make_node(value):
    return {"value": value, "left":None, "right":None}

def build():
    root = make_node(50)

    root["left"] = make_node(30)
    root["right"] = make_node(70)

    root["left"]["left"] = make_node(20)
    root["left"]["right"] = make_node(40)

    root["right"]["left"] = make_node(60)
    root["right"]["right"] = make_node(80)

    return root
root= build()
print(root)


# Find leftmost
node = root

while node["left"] is not None:
    node = node["left"]

print("Leftmost:", node["value"])


# Find rightmost
node = root

while node["right"] is not None:
    node = node["right"]

print("Rightmost:", node["value"])

