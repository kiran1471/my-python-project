def friend_count(graph, name):
    """How many friends does `name` have?"""
    # TODO: 0 if the name is not in the graph, otherwise len of their list.
    return 0


def are_friends(graph, a, b):
    """Is there a direct link between a and b?"""
    # TODO: careful - check that `a` is in the graph before looking a up,
    #       or you will get a KeyError.
    return False


def most_friends(graph):
    """Return the name with the most friends, and how many."""
    # TODO: loop over the graph keeping the best name and best count so far.
    #       Return them as a tuple:  return best, best_count
    return "", 0


FRIENDS = {
    "Aisha": ["Ben", "Carla"],
    "Ben":   ["Aisha", "Dev"],
    "Carla": ["Aisha", "Dev"],
    "Dev":   ["Ben", "Carla", "Eli"],
    "Eli":   ["Dev"],
}

def count_friends(graph, person):
    if person in graph:
        return len(graph[person])
    return 0


def are_friends(graph, a, b):
    if a in graph and b in graph[a]:
        return True
    return False


def most_friends(graph):
    max_person = None
    max_count = 0

    for person in graph:
        if len(graph[person]) > max_count:
            max_count = len(graph[person])
            max_person = person

    return max_person


print("Aisha has", count_friends(FRIENDS, "Aisha"), "friends")

print("Aisha and Ben:", are_friends(FRIENDS, "Aisha", "Ben"))
print("Aisha and Eli:", are_friends(FRIENDS, "Aisha", "Eli"))

print("Person with most friends:", most_friends(FRIENDS))