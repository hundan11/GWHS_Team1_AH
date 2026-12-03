#!/usr/bin/env bash
# Injected at every session start to link the hooks in .githooks/

shopt -s nullglob
for root in "${RENKU_MOUNT_DIR:-}" "${RENKU_WORKING_DIR:-}" /home/renku/work; do
	[[ -n $root && -d $root ]] || continue
	# in every repo
	for git_dir in "$root"/.git "$root"/*/.git; do
		[[ -d $git_dir ]] || continue
		repo=${git_dir%/.git}
		git -C "$repo" config core.hooksPath >/dev/null 2>&1 && continue
		for name in pre-commit pre-push; do
			hook=$git_dir/hooks/$name
			[[ -f $repo/.githooks/$name ]] || continue
			[[ -e $hook || -L $hook ]] && continue
			mkdir -p "$git_dir/hooks" 2>/dev/null &&
				ln -s "../../.githooks/$name" "$hook" 2>/dev/null &&
				echo "install-git-hooks: $name enabled in $repo" >&2
		done
	done
done
exit 0
