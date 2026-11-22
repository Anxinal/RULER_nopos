"""
Variable tracking with reassignment. Same CLI as variable_tracking.py plus --reassignment.

Each round of reassignment picks one variable per chain and reassigns it from a variable
of a different chain (`VAR X = VAR Y`), moving X to Y's chain. Statements take effect in
the order generate_reassignment returns them. The answer is computed by executing the
inserted statements in text order, and checked against generate_reassignment's bookkeeping.

Everything else is reused from variable_tracking.py: only generate_input_output differs,
and it is swapped into that module so its sampling loop and main() pick it up.
"""
import random
import re
from nltk.tokenize import sent_tokenize
from constants import TASKS
import variable_tracking as vt

vt.parser.add_argument("--reassignment", type=int, default=3, help='number of reassignment rounds')
args = vt.args = vt.parser.parse_args()


def generate_reassignment(num_chains, num_hops, is_icl=False, reassignment_count = 3):
    vars_ret, chain_ret = vt.generate_chains(num_chains, num_hops, is_icl)
    if num_chains == 1:
        return vars_ret, chain_ret, [], vars_ret
    reassignment_chain = []
    # var_ret_after[i]: the variables holding chain i's value once all rounds have run.
    # A copy, so vars_ret keeps the original chains.
    var_ret_after = [list(v) for v in vars_ret]

    def swap_var_in_ret(target_idx, target_var, change_idx):
        # move target_var from chain target_idx to chain change_idx
        var_ret_after[target_idx].remove(target_var)
        var_ret_after[change_idx].append(target_var)

    round_idx = 0
    while round_idx < reassignment_count:
        # One round: a bijection chain i -> perm[i] with no fixed point, so every chain
        # gives away exactly one variable and receives exactly one; chain sizes never change.
        perm = list(range(num_chains))
        while any(i == p for i, p in enumerate(perm)):
            random.shuffle(perm)
        targets = [random.choice(chain) for chain in var_ret_after]
        for target_idx, change_idx in enumerate(perm):
            # The source is never the variable leaving its own chain this round, so no
            # source is a target of this round: every source keeps its value for the whole
            # round and the statements of a round can be executed in any order.
            source = random.choice([v for v in var_ret_after[change_idx] if v != targets[change_idx]])
            reassignment_chain.append(f"VAR {targets[target_idx]} = VAR {source} ")
        for target_idx, change_idx in enumerate(perm):
            swap_var_in_ret(target_idx, targets[target_idx], change_idx)
        round_idx += 1
    return vars_ret, chain_ret, reassignment_chain, var_ret_after


def statement_vars(line):
    return re.findall(r"VAR ([A-Z]+)", line)


def interleave_with_reassignment(chains, reassignments):
    """Randomly interleave the chains and the reassignment list into one ordered list.

    Each list keeps its own order, so reassignments take effect in the order they were
    generated. A reassignment `VAR X = VAR Y` is emitted only after Y is defined and
    after every chain statement that mentions X (its definition and the one that copies
    it to the next hop), so it changes the value of X alone and never its successors.
    Queues are drawn in proportion to their remaining length, which spreads the
    reassignments over the text instead of bunching them at either end.
    """

    queues = [list(chain) for chain in chains]
    pending = [list(reassignments)]
    defined = set()
    flat = []
    while any(queues) or pending[0]:
        blocked = {v for q in queues for line in q for v in statement_vars(line)}
        ready = [q for q in queues if q]
        if pending[0]:
            target, source = statement_vars(pending[0][0])
            if target not in blocked and source in defined:
                ready.append(pending[0])
        q = random.choices(ready, weights=[len(q) for q in ready])[0]
        line = q.pop(0)
        defined.add(statement_vars(line)[0])
        flat.append(line)
    return flat


def execute(lines):
    """Run the assignments in order; returns {name: value} in order of first assignment."""
    env = {}
    for line in lines:
        target, is_var, source = re.fullmatch(r"VAR ([A-Z]+) = (VAR )?(\w+)", line.strip()).groups()
        env[target] = env[source] if is_var else source
    return env


def generate_input_output(num_noises, num_chains, num_hops, is_icl=False):

    _, chains, reassignments, vars_after = generate_reassignment(num_chains, num_hops, is_icl=is_icl,
                                                                 reassignment_count=args.reassignment)
    value = chains[0][0].split("=")[-1].strip()
    chains_flat = interleave_with_reassignment(chains, reassignments)
    answer = [name for name, v in execute(chains_flat).items() if v == value]
    # The text, executed in order, must agree with generate_reassignment's bookkeeping.
    assert set(answer) == set(vars_after[0]), (answer, vars_after[0], reassignments)

    if args.type_haystack == 'essay':
        text = " ".join(vt.haystack[:num_noises])
        document_sents = sent_tokenize(text.strip())
        insertion_positions = [0] + \
                              sorted([int(len(document_sents) * (depth / 100)) for depth in random.sample(vt.DEPTHS, len(chains_flat))]) + \
                              [len(document_sents)]
        document_sents_list = []
        for i in range(1,len(insertion_positions)):
            last_pos = insertion_positions[i-1]
            next_pos = insertion_positions[i]
            document_sents_list.append(" ".join(document_sents[last_pos:next_pos]))
            if i-1 < len(chains_flat):
                document_sents_list.append(chains_flat[i-1].strip() + ".")
        context = " ".join(document_sents_list)

    elif args.type_haystack == 'noise':
        # Statements occupy random slots of the final list, keeping their order.
        total = num_noises + len(chains_flat)
        slots = set(random.sample(range(total), len(chains_flat)))
        lines = iter(chains_flat)
        sentences = [next(lines) if i in slots else vt.haystack for i in range(total)]
        context = "\n".join(sentences)

    context = context.replace(". \n", ".\n")

    template = args.template
    if is_icl and template != TASKS['variable_tracking']['template'] + TASKS['variable_tracking']['answer_prefix']:
        # remove model template
        new_template = ""
        if len(TASKS['variable_tracking']['template']) > 0:
            new_template = TASKS['variable_tracking']['template']
        if len(TASKS['variable_tracking']['answer_prefix']) > 0:
            new_template += TASKS['variable_tracking']['answer_prefix']
        template = new_template

    input_text = template.format(
        context=context,
        query=value,
        num_v=len(answer)
    )

    return input_text, answer


# vt.sys_vartrack_w_noise_random looks generate_input_output up in vt's globals at call time.
vt.generate_input_output = generate_input_output

if __name__=="__main__":
    vt.main()
