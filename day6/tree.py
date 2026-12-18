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

def print_tree(node, space=0):
    if node is None:
        return

    print_tree(node["right"], space + 5)
    print(" " * space + str(node["value"]))
    print_tree(node["left"], space + 5)

root = build()
print_tree(root)
