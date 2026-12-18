#!/usr/bin/env bash
# Optional helper: archives evaluation_results/ and data/ into
# evaluation_results.zip and data.zip, for example to move results between
# machines. Nothing else in the repository needs it.

set -euo pipefail

usage() {
    cat <<EOF
Usage: bash ${0##*/} [--output_dir DIR]

Writes evaluation_results.zip (from evaluation_results/) and data.zip (from
data/) of this repository into DIR (default: the repository root), replacing
existing archives of the same name. A missing folder is skipped. Files larger
than \$MAX_FILE_SIZE (default 100M, in find -size units) are stored without
compression. Needs the zip program.

Options:
  --output_dir DIR  directory for the archives; it must exist
  -h, --help        show this message
EOF
}

usage_error() {
    echo "Error: $*" >&2
    echo >&2
    usage >&2
    exit 2
}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="$REPO_ROOT"
MAX_FILE_SIZE="${MAX_FILE_SIZE:-100M}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --output_dir)
            if [ "$#" -lt 2 ]; then
                usage_error "--output_dir needs a value"
            fi
            OUTPUT_DIR="$2"
            shift
            ;;
        --output_dir=*)
            OUTPUT_DIR="${1#*=}"
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage_error "unknown argument '$1'"
            ;;
    esac
    shift
done

if [ ! -d "$OUTPUT_DIR" ]; then
    usage_error "output directory '${OUTPUT_DIR}' does not exist"
fi
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

if ! command -v zip > /dev/null 2>&1; then
    echo "Error: zip is not installed" >&2
    exit 1
fi

CREATED=()

# zip_folder <folder under the repository root> <archive name>
zip_folder() {
    local source_dir="${REPO_ROOT}/$1"
    local output_zip="${OUTPUT_DIR}/$2"

    if [ ! -d "$source_dir" ]; then
        echo "Skipping missing folder: ${source_dir}" >&2
        return 0
    fi
    if [ -z "$(find "$source_dir" -type f -print -quit)" ]; then
        echo "Skipping empty folder: ${source_dir}" >&2
        return 0
    fi

    echo "Creating ${output_zip}"
    rm -f "$output_zip"

    local store_list
    store_list="$(mktemp)"
    local zip_status=0

    # set -e does not apply inside a subshell followed by ||, so every step
    # checks its own status.
    (
        cd "$source_dir" || exit
        find . -type f -size +"$MAX_FILE_SIZE" | sed 's|^\./||' > "$store_list" || exit

        if [ -s "$store_list" ]; then
            echo "Storing files larger than ${MAX_FILE_SIZE} without compression:" >&2
            sed 's/^/  /' "$store_list" >&2

            if [ -n "$(find . -type f ! -size +"$MAX_FILE_SIZE" -print -quit)" ]; then
                zip -r "$output_zip" . -x@"$store_list" || exit
            fi
            zip -0 "$output_zip" -@ < "$store_list" || exit
        else
            zip -r "$output_zip" . || exit
        fi
    ) || zip_status=$?

    rm -f "$store_list"
    if [ "$zip_status" -ne 0 ]; then
        echo "Error: zip failed for ${source_dir}" >&2
        return "$zip_status"
    fi
    CREATED+=("$output_zip")
}

zip_folder evaluation_results evaluation_results.zip
zip_folder data data.zip

if [ "${#CREATED[@]}" -eq 0 ]; then
    echo "Nothing to archive: evaluation_results/ and data/ are missing or empty."
    exit 0
fi

echo "Created:"
for archive in "${CREATED[@]}"; do
    echo "  ${archive}"
done
