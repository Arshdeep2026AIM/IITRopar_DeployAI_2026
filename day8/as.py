import ast
import operator


ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

tree = ast.parse("2*2+2 ".strip(), mode = "eval")
print(tree.body.left.right, tree.body.right)
print(ALLOWED_BINOPS[type(tree.body.op)](2, 2))