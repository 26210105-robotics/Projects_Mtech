from glob import glob

from setuptools import setup

package_name = "pen_ds_assemble"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name, package_name + ".ds_toolbox"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Saikrishna",
    description="DS-coupled overhead-camera pen cap assembly with Franka FR3 + HEAL",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "pick_assemble = pen_ds_assemble.pick_assemble:main",
            "pen_detect = pen_ds_assemble.pen_detect:main",
        ],
    },
)
