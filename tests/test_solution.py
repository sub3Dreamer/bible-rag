def solution(n, computers):
    answer = 0

    visited = [False] * n

    for i in range(n):
        if visited[i] == False:
            visited[i] = True
            answer += 1
            dfs(n, computers, visited, i)

    return answer

def dfs(n, computers, visited, node):
    for i in range(n):
        if visited[i] == False and computers[node][i] == 1:
            visited[i] = True
            return dfs(n, computers, visited, i)

print(solution(3, [[1, 1, 0], [1, 1, 0], [0, 0, 1]])) # 2
print(solution(3, [[1, 1, 0], [1, 1, 1], [0, 1, 1]])) # 1