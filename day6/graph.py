FRIENDS = {
    "Aisha": ["Ben", "Carla"],
    "Ben":   ["Aisha", "Dev"],
    "Carla": ["Aisha", "Dev"],
    "Dev":   ["Ben", "Carla", "Eli"],
    "Eli":   ["Dev"],
}


def add_person(graph, name):
    """Put name in the graph with no friends yet - unless already there."""
    # TODO: if name is not already a key in graph, give it an empty list.
    if name not in graph:
        graph[name] = []


def add_friendship(graph, a, b):
    """Link a and b BOTH ways. Friendship is mutual."""
    # TODO: make sure BOTH names exist, then append each to the other's
    #       list - but only if they are not already in there.
    add_person(graph, a)
    add_person(graph, b)


    FRIENDS = {
    "Aisha": ["Ben", "Carla"],
    "Ben":   ["Aisha", "Dev"],
    "Carla": ["Aisha", "Dev"],
    "Dev":   ["Ben", "Carla", "Eli"],
    "Eli":   ["Dev"],
}


def add_person(graph, name):
    
    if name not in graph:
        graph[name] = []


def add_friendship(graph, a, b):
    
    
    add_person(graph, a)
    add_person(graph, b)

    
    if b not in graph[a]:
        graph[a].append(b)

    
    if a not in graph[b]:
        graph[b].append(a)


print("Aisha's friends:", FRIENDS["Aisha"])
print("Dev's friends:", FRIENDS["Dev"])
print("Carla's friends:",FRIENDS["Carla"])