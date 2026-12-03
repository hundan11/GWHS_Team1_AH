#!/usr/bin/env bash
# Injected at every session start to export the secrets into envvars to be picked up by the CLIs 

dir=/secrets # the default secret mount
[[ -d $dir ]] || exit 0
{ true >&3; } 2>/dev/null || exit 0 

for name in ANTHROPIC_API_KEY OPENAI_API_KEY COPILOT_GITHUB_TOKEN HF_TOKEN; do
	[[ -s $dir/$name ]] || continue
	value=$(<"$dir/$name")
	[[ -n $value && $value != *$'\n'* ]] || continue
	value=${value//\\/\\\\}
	value=${value//\"/\\\"}
	printf '%s = "%s"\n' "$name" "$value" >&3
	echo "load-session-secrets: $name set" >&2
done
exit 0
