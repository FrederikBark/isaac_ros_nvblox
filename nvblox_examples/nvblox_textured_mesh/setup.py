from glob import glob

from setuptools import setup

package_name = 'nvblox_textured_mesh'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*')),
        ('share/' + package_name + '/config', glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Frederik Bark',
    maintainer_email='bark@sim.tu-darmstadt.de',
    description='Chunked, simplified, textured mesh export of the nvblox map',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'textured_mesh_exporter = nvblox_textured_mesh.exporter_node:main',
        ],
    },
)
